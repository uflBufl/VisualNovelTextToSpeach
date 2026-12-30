"""Full-frame text candidates; detection never grants permission to speak."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from functools import partial
from importlib import import_module
from numbers import Real
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from vntts.asset_integrity import AssetError, ModelIntegrityError
from vntts.games import find_scene_entry
from vntts.model_assets import ModelAsset, ModelAssetManager, ModelDownloadCancelled
from vntts.ocr.assets import (
    RecognitionFilesUnavailable,
    recognition_assets,
    recognition_repair_hint,
)
from vntts.ocr.layout import has_dialogue_pixels
from vntts.ocr.rapidocr_inputs import bgr_pixels, model_config
from vntts.ocr.recognition_cache import CachedRecognition
from vntts.ocr.regions import DialogRegion
from vntts.ocr.screen_text import ScreenTextDetection, TextLine, center_in_region

if TYPE_CHECKING:
    import onnxruntime

_DETECTOR_FILENAME = "ch_PP-OCRv4_det_mobile.onnx"
SCENE_DETECTION_MAX_SIDE = 640
_DETAIL_MAX_SIDE = 1280
TEXT_DETECTION_DOWNLOAD_BYTES = 4_745_517
_DETECTOR_ASSET = ModelAsset(
    name="rapidocr/ppocrv4-mobile-det",
    urls=(
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.2/"
        "onnx/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx",
    ),
    sha256={
        _DETECTOR_FILENAME: "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"
    },
)


class StoryTextModelRequired(ModelIntegrityError, RecognitionFilesUnavailable):
    """The optional managed story text detector needs explicit installation."""


def _bundled_recognizer_path() -> Path:
    try:
        rapidocr = import_module("rapidocr")
        import_module("onnxruntime")
    except ImportError as error:
        raise RecognitionFilesUnavailable(
            "Screen text detection requires RapidOCR and ONNX Runtime. Run `uv sync`."
        ) from error
    package_file = rapidocr.__file__
    if package_file is None:
        raise RecognitionFilesUnavailable(
            "RapidOCR installation has no model directory"
        )
    recognizer_path = Path(package_file).parent / "models" / "PP-OCRv6_rec_small.onnx"
    if not recognizer_path.is_file():
        raise RecognitionFilesUnavailable(
            f"Screen text recognition model is missing: {recognizer_path}. "
            "Install a RapidOCR release bundling PP-OCRv6 small recognition."
        )
    return recognizer_path


def cached_text_detection_models(
    manager: ModelAssetManager | None = None,
) -> tuple[Path, Path]:
    """Return verified local models, without downloading or modifying the cache."""
    recognizer_path = _bundled_recognizer_path()
    try:
        directory = recognition_assets(manager).cached_path(
            _DETECTOR_ASSET.name, asset=_DETECTOR_ASSET
        )
    except (AssetError, OSError) as error:
        raise StoryTextModelRequired(
            f"Scene text recognition files are missing or damaged. {recognition_repair_hint()}"
        ) from error
    return directory / _DETECTOR_FILENAME, recognizer_path


def prepare_text_detection_models(
    manager: ModelAssetManager | None = None,
    progress: Callable[[int | None, str], object] | None = None,
    cancel_event: Event | None = None,
) -> tuple[Path, Path]:
    """Explicit installation; runtime and preview must use the cached API."""
    if cancel_event is not None and cancel_event.is_set():
        raise ModelDownloadCancelled("Screen text model preparation cancelled")
    recognizer_path = _bundled_recognizer_path()
    directory = (manager or ModelAssetManager()).download(
        _DETECTOR_ASSET.name,
        asset=_DETECTOR_ASSET,
        progress=progress,
        cancel_event=cancel_event,
    )
    detector_path = directory / _DETECTOR_FILENAME
    if cancel_event is not None and cancel_event.is_set():
        raise ModelDownloadCancelled("Screen text model preparation cancelled")
    return detector_path, recognizer_path


def _configure_cpu(options: onnxruntime.SessionOptions, *, thread_limit: int) -> None:
    # Detection and recognition run in sequence. Let the inactive model's
    # threads sleep and leave room for the game and speech.
    available = max(1, (os.process_cpu_count() or 1) // 2)
    options.intra_op_num_threads = min(thread_limit, available)
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")


class ScreenTextDetector:
    """Lazy PP-OCRv4 mobile detection and PP-OCRv6 small line recognition.

    Models must already exist in RapidOCR's installed models directory, or be
    supplied explicitly. No model, dictionary or font downloads are performed.
    A detector belongs to one worker; inference calls must not overlap.
    """

    def __init__(
        self,
        *,
        detector_path: str | Path | None = None,
        recognizer_path: str | Path | None = None,
    ) -> None:
        self.detector_path = detector_path
        self.recognizer_path = recognizer_path
        self._detector: Callable[..., Any] | None = None
        self._recognizer: Callable[..., Any] | None = None
        self._crop_line: Callable[..., Any] | None = None

    def _load_models(self) -> None:
        if self._detector is not None:
            return
        try:
            import onnxruntime
            import rapidocr
            from rapidocr.ch_ppocr_rec import TextRecInput, TextRecognizer
            from rapidocr.utils.parse_parameters import ParseParams
            from rapidocr.utils.process_img import get_rotate_crop_image
            from rapidocr.utils.typings import ModelType, OCRVersion

            from vntts.ocr.rapidocr_detector import ScreenDetector
        except ImportError as error:
            raise RuntimeError(
                "Screen text detection requires RapidOCR and ONNX Runtime. "
                "Run `uv sync`."
            ) from error

        root = Path(rapidocr.__file__).parent
        detector_path = (
            Path(self.detector_path)
            if self.detector_path
            else (root / "models" / "ch_PP-OCRv4_det_mobile.onnx")
        )
        recognizer_path = (
            Path(self.recognizer_path)
            if self.recognizer_path
            else (root / "models" / "PP-OCRv6_rec_small.onnx")
        )
        for path in (detector_path, recognizer_path):
            if not path.is_file():
                raise RuntimeError(
                    f"Screen text model is missing: {path}. Prepare PP-OCRv4 mobile "
                    "detection and PP-OCRv6 small recognition assets before reading; "
                    "or pass their local paths to ScreenTextDetector."
                )

        class LocalTextRecognizer(TextRecognizer):
            def __init__(self, cfg: Any) -> None:
                super().__init__(cfg)
                # Older RapidOCR versions call the engine for full logits.
                infer = getattr(self.session, "infer_argmax", None)
                if callable(infer):
                    self.session = CachedRecognition(infer)

            def get_character_dict(self, cfg: Any) -> tuple[list[str], None]:
                if not self.session.have_key():
                    raise RuntimeError(
                        "Screen text recognition requires an ONNX model with an "
                        "embedded character dictionary; no dictionary was downloaded."
                    )
                return self.session.get_character_list(), None

        cfg = model_config(ParseParams.load(root / "config.yaml"))
        cfg.Det.ocr_version = OCRVersion.PPOCRV4
        cfg.Det.model_type = ModelType.MOBILE
        cfg.Det.model_path = str(detector_path)
        cfg.Det.limit_side_len = _DETAIL_MAX_SIDE
        cfg.Det.limit_type = "max"
        cfg.Rec.ocr_version = OCRVersion.PPOCRV6
        cfg.Rec.model_type = ModelType.SMALL
        cfg.Rec.model_path = str(recognizer_path)
        cfg.Rec.font_path = None
        # More recognition threads changed rounded line confidence in replay.
        # Keep the higher limit for box detection only.
        engine = cfg.EngineConfig.onnxruntime
        for section, limit in ((cfg.Det, 4), (cfg.Rec, 2)):
            options = onnxruntime.SessionOptions()
            _configure_cpu(options, thread_limit=limit)
            options.enable_cpu_mem_arena = engine.enable_cpu_mem_arena
            options.log_severity_level = 4
            section.session = onnxruntime.InferenceSession(
                section.model_path,
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        detector = ScreenDetector(cfg.Det)
        recognizer = LocalTextRecognizer(cfg.Rec)
        self._recognizer = lambda crops: recognizer(TextRecInput(crops))
        self._crop_line = get_rotate_crop_image
        self._detector = detector

    def detect(
        self,
        image: Image.Image,
        *,
        allowed_region: DialogRegion | None = None,
        covered_region: DialogRegion | None = None,
        dialogue_region: DialogRegion | None = None,
        detect_anecdotes: bool = True,
        detailed: bool = False,
    ) -> ScreenTextDetection:
        if image.width <= 0 or image.height <= 0:
            raise ValueError("Screen text detection requires a nonempty image")
        self._load_models()
        assert self._detector and self._recognizer and self._crop_line
        # The worker already sends RGB. Avoid copying the whole window just to
        # inspect the dialogue strip.
        original = image if image.mode == "RGB" else image.convert("RGB")
        # A page may overlap the dialogue strip. Even an unreadable entry
        # owns the frame until the page disappears.
        entry = find_scene_entry(
            original, allowed_region, detect_anecdotes=detect_anecdotes
        )
        if entry is not None:
            return entry.recognize(partial(self._recognize_regions, original))
        if (
            dialogue_region is not None
            and max(original.size) > SCENE_DETECTION_MAX_SIDE
            and (allowed_region is None or allowed_region.contains(dialogue_region))
        ):
            # A few newly typed letters can disappear when the entire window is
            # reduced for detection. Give the calibrated dialogue region priority.
            body = dialogue_region.crop(original)
            # On blank transitions go straight to full caption discovery. Pixel
            # brightness alone never selects a layout or rules out dark text.
            if has_dialogue_pixels(body.convert("L")):
                body_boxes, _ = self._permitted_boxes(body, None)
                if body_boxes:
                    return ScreenTextDetection((), dialogue_text_present=True)
        normalized, valid_boxes = self._permitted_boxes(
            original,
            allowed_region,
            max_side=_DETAIL_MAX_SIDE if detailed else SCENE_DETECTION_MAX_SIDE,
        )
        if dialogue_region is not None and any(
            center_in_region(region, dialogue_region) for region in normalized
        ):
            # Empty or uncertain line OCR must not displace visible lower dialogue.
            return ScreenTextDetection((), dialogue_text_present=True)
        if covered_region is not None:
            retained = {
                index
                for index, region in enumerate(normalized)
                if not center_in_region(region, covered_region)
            }
            valid_boxes = [
                box for index, box in enumerate(valid_boxes) if index in retained
            ]
            normalized = [
                region for index, region in enumerate(normalized) if index in retained
            ]
        if not valid_boxes:
            return ScreenTextDetection(())
        full_pixels = bgr_pixels(original)
        crops = [self._crop_line(full_pixels, box) for box in valid_boxes]
        del full_pixels
        lines = self._recognize_lines(normalized, crops)
        return ScreenTextDetection(
            tuple(sorted(lines, key=lambda line: (line.box.top, line.box.left)))
        )

    def _recognize_regions(
        self, image: Image.Image, boxes: tuple[DialogRegion, ...]
    ) -> tuple[TextLine, ...]:
        crops = [bgr_pixels(box.crop(image)) for box in boxes]
        return self._recognize_lines(boxes, crops)

    def _recognize_lines(
        self, boxes: Sequence[DialogRegion], crops: list[np.ndarray]
    ) -> tuple[TextLine, ...]:
        assert self._recognizer is not None
        recognized = self._recognizer(crops)
        if recognized.txts is None or recognized.scores is None:
            raise ValueError("Screen text recognizer returned no line results")
        lines = []
        for box, text, score in zip(
            boxes, recognized.txts, recognized.scores, strict=True
        ):
            if not isinstance(text, str):
                raise ValueError("Screen text recognizer returned invalid text")
            if isinstance(score, bool) or not isinstance(score, Real):
                raise ValueError("Screen text recognizer returned invalid confidence")
            line = TextLine(box, text.strip(), float(score) * 100)
            if line.text:
                lines.append(line)
        return tuple(lines)

    def _permitted_boxes(
        self,
        image: Image.Image,
        allowed_region: DialogRegion | None,
        *,
        max_side: int = SCENE_DETECTION_MAX_SIDE,
    ) -> tuple[list[DialogRegion], list[np.ndarray]]:
        assert self._detector is not None
        small = image
        if max(image.size) > max_side:
            small = image.copy()
            small.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        pixels = bgr_pixels(small)
        output = self._detector(pixels)
        if output.boxes is None or not len(output.boxes):
            return [], []
        boxes = np.asarray(output.boxes, dtype=np.float64)
        if boxes.ndim != 3 or boxes.shape[1:] != (4, 2) or not np.isfinite(boxes).all():
            raise ValueError("Screen text detector returned malformed line boxes")
        boxes *= np.array([image.width / small.width, image.height / small.height])
        boxes[:, :, 0] = boxes[:, :, 0].clip(0, image.width)
        boxes[:, :, 1] = boxes[:, :, 1].clip(0, image.height)
        normalized: list[DialogRegion] = []
        valid_boxes = []
        for box in boxes:
            left, top = box.min(axis=0) / image.size
            right, bottom = box.max(axis=0) / image.size
            if right <= left or bottom <= top:
                raise ValueError("Screen text detector returned an empty line box")
            region = DialogRegion(
                float(left), float(top), float(right - left), float(bottom - top)
            )
            if allowed_region is not None and not allowed_region.contains(region):
                continue
            normalized.append(region)
            valid_boxes.append(box.astype(np.float32))
        return normalized, valid_boxes
