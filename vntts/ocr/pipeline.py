"""Preprocess a dialogue image and coordinate recognition and fallback attempts."""

from collections.abc import Callable
from dataclasses import replace
from typing import TypeVar

import numpy as np
import pytesseract
from PIL import Image, ImageEnhance, ImageOps

from vntts.dialog import MAX_CHARACTER_NAME_LENGTH, is_probable_character_name
from vntts.ocr.foreground import (
    InkThreshold,
    PeriodRun,
    dialogue_ink_threshold,
    extract_period_runs,
    restore_period_runs,
)
from vntts.ocr.layout import (
    detect_standalone_ellipsis_frame,
    resolve_ocr_regions,
    speaker_glyphs_visible,
    visible_speaker_span,
)
from vntts.ocr.parsing import (
    VoiceRegistry,
    calculate_ocr_confidence,
    clean_dialog_lines,
    clean_dialog_lines_from_data,
    crop_dialog_text,
    extract_ocr_lines,
    has_ocr_geometry,
    is_speaker_ocr_noise,
    normalize_dialogue_ocr_text,
    normalize_recognized_speaker,
    parse_recognized_dialog,
    recognize_speaker_from_data,
    recognized_words,
    recover_initial_pronoun,
)
from vntts.ocr.regions import OCRRegions
from vntts.ocr.result import OcrData, OCRResult, default_minimum_ocr_confidence
from vntts.ocr.tesseract_config import tesseract_config
from vntts.ocr.timeout import ocr_budget

OcrTextRecognizer = Callable[..., str]
OcrDataRecognizer = Callable[..., OcrData]
OcrCombinedRecognizer = Callable[
    [Image.Image, str, Callable[[], float | None]], tuple[str, OcrData]
]
OcrSparseRecognizer = Callable[
    [Image.Image, Callable[[], float | None]], tuple[str, float]
]
_OcrValue = TypeVar("_OcrValue")


def _call_ocr(
    recognizer: Callable[..., _OcrValue],
    image: Image.Image,
    remaining_timeout: Callable[[], float | None],
    **options: object,
) -> _OcrValue:
    timeout = remaining_timeout()
    if timeout is not None:
        options["timeout"] = timeout
    return recognizer(image, **options)


def preprocess_dialog_image(image: Image.Image, *, enhance: bool = True) -> Image.Image:
    image = ImageOps.grayscale(image)
    if enhance:
        # A short line can occupy less than 1% of the crop; clipping loses its glyphs.
        image = ImageOps.autocontrast(image)
        image = ImageEnhance.Contrast(image).enhance(1.8)
        scale = max(1.0, min(2.0, 600 / max(1, image.height)))
        if scale > 1:
            image = image.resize(
                (round(image.width * scale), round(image.height * scale)),
                Image.Resampling.LANCZOS,
            )
    return ImageOps.invert(image) if np.median(np.asarray(image)) < 128 else image


def recognize_dialog_image(
    image: Image.Image,
    voice_registry: VoiceRegistry | None = None,
    recognize_text: OcrTextRecognizer | None = None,
    recognize_data: OcrDataRecognizer | None = None,
    language: str = "eng",
    *,
    recognize_combined: OcrCombinedRecognizer | None = None,
) -> tuple[str, str]:
    result = recognize_dialog_image_result(
        image,
        voice_registry,
        recognize_text,
        recognize_data,
        language=language,
        recognize_combined=recognize_combined,
    )
    return result.character, result.text


def recognize_dialog_image_result(
    image: Image.Image,
    voice_registry: VoiceRegistry | None = None,
    recognize_text: OcrTextRecognizer | None = None,
    recognize_data: OcrDataRecognizer | None = None,
    *,
    minimum_confidence: float = default_minimum_ocr_confidence,
    language: str = "eng",
    timeout: float | None = None,
    cancelled: Callable[[], bool] | None = None,
    ocr_regions: OCRRegions | None = None,
    layout_resolved: bool = False,
    recognize_combined: OcrCombinedRecognizer | None = None,
    recognize_sparse: OcrSparseRecognizer | None = None,
    diagnose_missing_sparse_model: bool = False,
) -> OCRResult:
    remaining_timeout = ocr_budget(timeout, cancelled)
    if recognize_data is None or (
        recognize_combined is None and recognize_text is None
    ):
        from vntts.ocr.worker import recognize_dialog_image_result as recognize_native

        return recognize_native(
            image,
            voice_registry,
            recognize_text=recognize_text,
            recognize_data=recognize_data,
            recognize_combined=recognize_combined,
            recognize_sparse=recognize_sparse,
            minimum_confidence=minimum_confidence,
            language=language,
            timeout=remaining_timeout(),
            cancelled=cancelled,
            ocr_regions=ocr_regions,
            layout_resolved=layout_resolved,
            diagnose_missing_sparse_model=diagnose_missing_sparse_model,
        )

    # A captured frame may already have established that no divider exists.
    if not layout_resolved:
        ocr_regions = resolve_ocr_regions(image, ocr_regions)
    if ocr_regions is not None:
        speaker_image = ocr_regions.speaker.crop(image)
        dialogue_image = ocr_regions.dialogue.crop(image)
        ink_threshold = dialogue_ink_threshold(dialogue_image)
        speaker = _recognize_isolated_region(
            speaker_image,
            recognize_text,
            recognize_data,
            language,
            remaining_timeout,
            speaker=True,
            recognize_combined=recognize_combined,
            ink_threshold=ink_threshold,
        )
        dialogue = _recognize_isolated_region(
            dialogue_image,
            recognize_text,
            recognize_data,
            language,
            remaining_timeout,
            speaker=False,
            minimum_confidence=minimum_confidence,
            recognize_combined=recognize_combined,
            recognize_sparse=recognize_sparse,
            diagnose_missing_sparse_model=diagnose_missing_sparse_model,
            ink_threshold=ink_threshold,
        )
        speaker_noise = is_speaker_ocr_noise(
            speaker.text, speaker.confidence, minimum_confidence
        )
        character = normalize_recognized_speaker(
            "" if speaker_noise else speaker.text, voice_registry
        )
        return OCRResult(
            character,
            dialogue.text,
            min(speaker.confidence, dialogue.confidence)
            if not speaker_noise and speaker.text.strip()
            else dialogue.confidence,
            dialogue.profile,
            max(speaker.attempts, dialogue.attempts),
            processed_image=dialogue.processed_image,
            speaker_image=speaker.processed_image,
            speaker_confidence=speaker.confidence if speaker.text.strip() else None,
            dialogue_confidence=dialogue.confidence,
            speaker_note=(
                f"Name OCR noise ignored: {speaker.text}" if speaker_noise else ""
            ),
            sparse_model_needed=dialogue.sparse_model_needed,
        )

    remaining_timeout()
    return _recognize_preprocessed_dialog(
        preprocess_dialog_image(image),
        voice_registry,
        recognize_text,
        recognize_data,
        language,
        recognize_combined,
        remaining_timeout,
        recognize_sparse,
        diagnose_missing_sparse_model,
        minimum_confidence=minimum_confidence,
        source_image=image,
    )


def _recognize_isolated_region(
    image: Image.Image,
    recognize_text: OcrTextRecognizer | None,
    recognize_data: OcrDataRecognizer,
    language: str,
    remaining_timeout: Callable[[], float | None],
    *,
    speaker: bool,
    recognize_combined: OcrCombinedRecognizer | None,
    minimum_confidence: float = default_minimum_ocr_confidence,
    recognize_sparse: OcrSparseRecognizer | None = None,
    diagnose_missing_sparse_model: bool = False,
    ink_threshold: InkThreshold | None = None,
) -> OCRResult:
    remaining_timeout()
    if speaker:
        processed = preprocess_dialog_image(image)
        # Preprocessing already normalizes the background to light polarity.
        border = 10
        scale_x = processed.width / image.width
        scale_y = processed.height / image.height
        processed = ImageOps.expand(processed, border=border, fill=255)
        data = _call_ocr(
            recognize_data,
            processed,
            remaining_timeout,
            config=tesseract_config(7),
            output_type=pytesseract.Output.DICT,
            lang=language,
        )
        data = _visible_speaker_data(
            data, image, scale_x, scale_y, border, ink_threshold
        )
        text = " ".join(word for word, _confidence in recognized_words(data))
    else:
        periods: tuple[PeriodRun, ...] = ()
        if ink_threshold is None:
            processed = preprocess_dialog_image(image)
        else:
            ink = ink_threshold.mask(image)
            periods = extract_period_runs(ink)
            processed = Image.fromarray(np.where(ink, 0, 255).astype(np.uint8))
            if not periods:
                processed = preprocess_dialog_image(processed)
        if recognize_combined is not None:
            text, data = recognize_combined(processed, language, remaining_timeout)
        else:
            assert recognize_text is not None
            text = _call_ocr(
                recognize_text,
                processed,
                remaining_timeout,
                config=tesseract_config(6),
                lang=language,
            )
            data = _call_ocr(
                recognize_data,
                processed,
                remaining_timeout,
                config=tesseract_config(6),
                output_type=pytesseract.Output.DICT,
                lang=language,
            )
        text = normalize_dialogue_ocr_text(text, data, processed, language)
        text = restore_period_runs(text, data, periods)
    result = OCRResult(
        "Narrator",
        text,
        calculate_ocr_confidence(data),
        "sauvola",
        1,
        processed_image=processed,
    )
    if speaker:
        return result
    dialogue_source = ImageOps.invert(processed) if ink_threshold is not None else image
    if not text and detect_standalone_ellipsis_frame(
        dialogue_source, dialogue_only=True
    ):
        return replace(result, text="...")
    return _recover_sparse_dialogue(
        result,
        dialogue_source,
        language,
        remaining_timeout,
        recognize_sparse,
        diagnose_missing_sparse_model,
        minimum_confidence=minimum_confidence,
    )


def _recover_sparse_dialogue(
    result: OCRResult,
    image: Image.Image,
    language: str,
    remaining_timeout: Callable[[], float | None],
    recognize_sparse: OcrSparseRecognizer | None,
    diagnose_missing_sparse_model: bool = False,
    *,
    minimum_confidence: float,
    isolated_crop: Image.Image | None = None,
) -> OCRResult:
    if (
        recognize_sparse is None and not diagnose_missing_sparse_model
    ) or language.casefold() not in {"eng", "en"}:
        return result
    # A short utterance can be misread as a single low-confidence word.
    # Never substitute a compact fragment for a sentence or a silent cue.
    has_text = bool(result.text.strip())
    if has_text:
        words = sum(any(c.isalnum() for c in word) for word in result.text.split())
        # A proven short body can be read as punctuation alone when its stroke
        # was missed. A visual ellipsis still retains its protected reading.
        short_symbols = (
            isolated_crop is not None and words == 0 and result.text != "..."
        )
        if (
            recognize_sparse is None
            or result.confidence >= minimum_confidence
            or (words != 1 and not short_symbols)
        ):
            return result
    from vntts.ocr.sparse import isolate_sparse_line

    remaining_timeout()
    crop = isolated_crop if isolated_crop is not None else isolate_sparse_line(image)
    remaining_timeout()
    if crop is None:
        return result
    if recognize_sparse is None:
        return replace(result, sparse_model_needed=True)
    text, confidence = recognize_sparse(crop, remaining_timeout)
    remaining_timeout()
    if has_text and (
        confidence < minimum_confidence or not any(c.isalnum() for c in text)
    ):
        return replace(result, attempts=result.attempts + 1)
    return replace(
        result,
        text=text.strip(),
        confidence=confidence,
        dialogue_confidence=confidence,
        profile="ppocrv5-sparse",
        attempts=result.attempts + 1,
        processed_image=crop,
    )


def _short_dialogue_without_split(
    result: OCRResult,
    source_image: Image.Image,
    text: str,
    data: OcrData,
    voice_registry: VoiceRegistry | None,
    minimum_confidence: float,
) -> OCRResult | None:
    from vntts.ocr.sparse import isolate_unrecognized_dialogue

    text = text.strip()
    speaker_line = None
    character = None
    body_text, body_confidence = "", 0.0
    name_like = False
    processed = result.processed_image
    assert processed is not None
    if text:
        text_lines = [line.strip() for line in text.splitlines() if line.strip()]
        if (
            len(text_lines) > 2
            or len(text_lines[0]) > MAX_CHARACTER_NAME_LENGTH
            or result.confidence < minimum_confidence
            or not has_ocr_geometry(data)
        ):
            return None
        name = text_lines[0]
        name_like = (
            is_probable_character_name(name)
            or normalize_recognized_speaker(name) == "???"
        )
        if not name_like and voice_registry is None:
            return None
        if len(text_lines) == 2:
            # The normal nameplate parser requires at least three characters of
            # dialogue and cleanup can discard punctuation with one letter.
            body = text_lines[1]
            if len(body) >= 3 and clean_dialog_lines(body):
                return None
            words = recognized_words(data)
            if not words or words[-1][0] != body:
                return None
            body_text, body_confidence = words[-1]
        lines = extract_ocr_lines(data)
        if [line.text for line in lines] != text_lines:
            return None
        line = lines[0]
        scale_x = source_image.width / processed.width
        scale_y = source_image.height / processed.height
        speaker_line = replace(
            line,
            left=round(line.left * scale_x),
            top=round(line.top * scale_y),
            right=round(line.right * scale_x),
            bottom=round(line.bottom * scale_y),
        )
    isolated = isolate_unrecognized_dialogue(source_image, speaker_line)
    if isolated is None:
        return None
    if speaker_line is not None:
        character = normalize_recognized_speaker(speaker_line.text, voice_registry)
        if character == speaker_line.text and not name_like:
            return None
    crop, ellipsis = isolated
    return replace(
        result,
        character=character or result.character,
        text="..." if ellipsis else body_text,
        confidence=body_confidence,
        processed_image=crop,
        speaker_image=processed if character else None,
        speaker_confidence=result.confidence if character and not body_text else None,
        dialogue_confidence=body_confidence,
    )


def _recognize_preprocessed_dialog(
    image: Image.Image,
    voice_registry: VoiceRegistry | None,
    recognize_text: OcrTextRecognizer | None,
    recognize_data: OcrDataRecognizer,
    language: str,
    recognize_combined: OcrCombinedRecognizer | None,
    remaining_timeout: Callable[[], float | None],
    recognize_sparse: OcrSparseRecognizer | None = None,
    diagnose_missing_sparse_model: bool = False,
    *,
    minimum_confidence: float = default_minimum_ocr_confidence,
    source_image: Image.Image | None = None,
) -> OCRResult:
    if recognize_combined is not None:
        recognized_text, data = recognize_combined(image, language, remaining_timeout)
    else:
        recognized_text = None
        data = _call_ocr(
            recognize_data,
            image,
            remaining_timeout,
            config=tesseract_config(6),
            output_type=pytesseract.Output.DICT,
            lang=language,
        )

    speaker = recognize_speaker_from_data(
        data,
        voice_registry,
        image_width=image.width,
        image_height=image.height,
    )
    if speaker is None and has_ocr_geometry(data):
        # PSM 6 is reliable for paragraph text but can merge a long decorative
        # separator into the short nameplate above it. Sparse-layout analysis
        # keeps those regions independent and recovers names such as Fatutu.
        sparse_data = _call_ocr(
            recognize_data,
            image,
            remaining_timeout,
            config=tesseract_config(11),
            output_type=pytesseract.Output.DICT,
            lang=language,
        )
        speaker = recognize_speaker_from_data(
            sparse_data,
            voice_registry,
            image_width=image.width,
            image_height=image.height,
        )
    dialog_image = None
    if speaker is not None:
        character, speaker_line = speaker
        dialog_image = crop_dialog_text(image, speaker_line)
        if recognize_combined is not None:
            dialog_text, dialog_data = recognize_combined(
                dialog_image, language, remaining_timeout
            )
        else:
            assert recognize_text is not None
            dialog_text = _call_ocr(
                recognize_text,
                dialog_image,
                remaining_timeout,
                config=tesseract_config(6),
                lang=language,
            )
            dialog_data = None
        dialog_lines = clean_dialog_lines(dialog_text)
        if dialog_lines:
            if dialog_data is None:
                dialog_data = _call_ocr(
                    recognize_data,
                    dialog_image,
                    remaining_timeout,
                    config=tesseract_config(6),
                    output_type=pytesseract.Output.DICT,
                    lang=language,
                )
            dialog_lines = clean_dialog_lines_from_data(dialog_data, dialog_lines)
            confidence = calculate_ocr_confidence(dialog_data)
            result = OCRResult(
                character,
                recover_initial_pronoun(
                    " ".join(dialog_lines), dialog_data, dialog_image, language
                ),
                confidence,
                "sauvola",
                1,
                processed_image=dialog_image,
                speaker_image=image,
                dialogue_confidence=confidence,
            )
            return _recover_sparse_dialogue(
                result,
                dialog_image,
                language,
                remaining_timeout,
                recognize_sparse,
                diagnose_missing_sparse_model,
                minimum_confidence=minimum_confidence,
            )

    if recognized_text is None:
        assert recognize_text is not None
        recognized_text = _call_ocr(
            recognize_text,
            image,
            remaining_timeout,
            config=tesseract_config(6),
            lang=language,
        )
    character, text = parse_recognized_dialog(recognized_text, voice_registry)
    text = recover_initial_pronoun(text, data, image, language)
    result = OCRResult(
        character,
        text,
        calculate_ocr_confidence(data),
        "sauvola",
        1,
        processed_image=image,
    )
    if language.casefold() in {"eng", "en"} and (
        result.text
        or (
            dialog_image is None
            and (recognize_sparse is not None or diagnose_missing_sparse_model)
        )
    ):
        remaining_timeout()
        short = _short_dialogue_without_split(
            result,
            source_image if source_image is not None else image,
            recognized_text,
            data,
            voice_registry,
            minimum_confidence,
        )
        remaining_timeout()
        if short is not None:
            return _recover_sparse_dialogue(
                short,
                image,
                language,
                remaining_timeout,
                recognize_sparse,
                diagnose_missing_sparse_model,
                minimum_confidence=minimum_confidence,
                isolated_crop=short.processed_image,
            )
    if dialog_image is None:
        return result
    if speaker is not None and recognized_text.strip() == speaker[1].text:
        # Sparse layout established the upper line as a name even though the
        # ordinary layout did not read anything else in the full frame.
        result = replace(
            result,
            character=speaker[0],
            text="",
            confidence=0.0,
            processed_image=dialog_image,
            speaker_image=image,
            speaker_confidence=result.confidence,
            dialogue_confidence=0.0,
        )
    recovered = _recover_sparse_dialogue(
        result,
        dialog_image,
        language,
        remaining_timeout,
        recognize_sparse,
        diagnose_missing_sparse_model,
        minimum_confidence=minimum_confidence,
    )
    if recovered.sparse_model_needed or recovered.profile != result.profile:
        return replace(
            recovered,
            character=speaker[0] if speaker else character,
            speaker_image=image,
            dialogue_confidence=recovered.confidence,
        )
    return recovered


def _visible_speaker_data(
    data: OcrData,
    image: Image.Image,
    scale_x: float,
    scale_y: float,
    border: int,
    expected_ink: InkThreshold | None,
) -> OcrData:
    if not all(key in data for key in ("left", "top", "width", "height")):
        return data if speaker_glyphs_visible(image) else {}
    boxes = []
    words = []
    confidences = []
    for word, conf, x, y, w, h in zip(
        *(
            data.get(key, ())
            for key in ("text", "conf", "left", "top", "width", "height")
        ),
        strict=False,
    ):
        if not isinstance(word, str) or not word.strip():
            continue
        if not (
            isinstance(x, int)
            and isinstance(y, int)
            and isinstance(w, int)
            and isinstance(h, int)
            and w > 0
            and h > 0
        ):
            continue
        boxes.append(
            (
                (x - border) / scale_x,
                (y - border) / scale_y,
                (x + w - border) / scale_x,
                (y + h - border) / scale_y,
            )
        )
        words.append(word)
        confidences.append(conf)
    span = visible_speaker_span(image, boxes, expected_ink)
    return {"text": words[span], "conf": confidences[span]}
