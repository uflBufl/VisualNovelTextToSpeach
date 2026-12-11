"""Diagnostic-only ASR comparison for a speech robustness corpus."""

from __future__ import annotations

import copy
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from statistics import median
from typing import Literal, Protocol, TypeAlias, TypedDict, runtime_checkable

import numpy as np
from durable_file import atomic_write_json
from numpy.typing import NDArray
from scipy.signal import resample_poly

from vntts.authoring.authority import (
    AuthoringAuthorityError,
    canonical_document_sha256,
    capture_authority_file,
    write_json_document_no_replace,
)
from vntts.authoring.bulk_generation import BulkGenerationError, sha256_control_path
from vntts.authoring.publication import no_replace_destination, publication_errors
from vntts.authoring.robustness_corpus import (
    SpeechRobustnessCorpusError,
    _read_pcm16,
    load_speech_robustness_corpus,
)
from vntts.json_types import decode_json, has_schema_version
from vntts.json_types import is_json_object as _is_json_document
from vntts.path_safety import read_regular_text

SPEECH_ROBUSTNESS_ASR_SCHEMA = "vntts.speech-robustness-asr-report"
SPEECH_ROBUSTNESS_ASR_VERSION = 3

_DIGIT_WORDS = dict(
    zip(
        "0123456789",
        "zero one two three four five six seven eight nine".split(),
        strict=True,
    )
)
_NUMERIC_FORMAT = re.compile(
    r"(?<![\w'’+\-−.,:/])(?:[+\-−]\s*|\.)?\(?\d+\)?"
    r"(?:\s*[.,:/\-]\s*\(?\d+\)?|\s+\(?\d+\)?)*(?![\w'’]|[.,:/+\-−]\w)"
)

JsonDocument: TypeAlias = dict[str, object]
_EditCounts: TypeAlias = tuple[int, int, int, int]


class _TranscriptComparison(TypedDict):
    expected_word_count: int
    observed_word_count: int
    distance: int
    substitutions: int
    insertions: int
    deletions: int
    word_error_rate: float
    missing_word_rate: float
    inserted_word_rate: float


class _AsrRecord(TypedDict):
    workspace_id: str
    queue_id: str
    audio_sha256: str
    text_sha256: str
    human_label: str
    provider: str
    expected_text: str
    observed_text: str
    comparison: _TranscriptComparison


class _RobustnessSample(TypedDict):
    workspace_id: str
    queue_id: str
    audio_sha256: str
    text_sha256: str
    human_label: str
    text: str
    audio: str
    synthesis: JsonDocument


class _AsrInput(TypedDict):
    array: NDArray[np.float32]
    sampling_rate: int


class _Transcriber(Protocol):
    def __call__(self, payload: bytes) -> str: ...


@runtime_checkable
class _BatchTranscriber(Protocol):
    def transcribe_many(self, payloads: Sequence[bytes]) -> Sequence[str]: ...


_RateMetric: TypeAlias = Literal[
    "word_error_rate", "missing_word_rate", "inserted_word_rate"
]


class SpeechRobustnessAsrError(RuntimeError):
    """ASR diagnostic evidence cannot be produced or validated."""


class WhisperDecodeLimit(SpeechRobustnessAsrError):
    """Whisper ran out of decoding steps before completing this clip."""


class _WhisperDecodeBudget:
    def __init__(self, audio: _AsrInput) -> None:
        seconds = len(audio["array"]) / audio["sampling_rate"]
        # Allow fast speech, subword splits and timestamps, including the
        # fixed overhead of very short utterances. Each clip has its own budget.
        self.remaining = max(32, 16 + ceil(12 * seconds))

    def __call__(self, input_ids: object, scores: object) -> bool:
        # Returning True here would let the pipeline publish a partial transcript.
        self.remaining -= 1
        if self.remaining < 0:
            raise WhisperDecodeLimit(
                "Whisper could not finish checking this recording."
            )
        return False


@dataclass(frozen=True)
class SpeechRobustnessAsrReport:
    """One validated text/content diagnostic report."""

    report_id: str
    document: JsonDocument
    corpus_directory: Path
    model_directory: Path

    def to_dict(self) -> JsonDocument:
        return copy.deepcopy(self.document)


def _words(text: str, *, normalize_numbers: bool = False) -> tuple[str, ...]:
    if normalize_numbers:
        # shortcut: only isolated English digits; qualify other number readings separately.
        text = _NUMERIC_FORMAT.sub(
            lambda match: _DIGIT_WORDS.get(match[0].strip("()"), match[0]), text
        )
    return tuple(
        token.lower().replace("’", "'")
        for token in re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text, flags=re.UNICODE)
    )


def _edit_counts(expected: Sequence[str], observed: Sequence[str]) -> dict[str, int]:
    previous: list[_EditCounts] = [
        (column, 0, column, 0) for column in range(len(observed) + 1)
    ]
    for row, expected_word in enumerate(expected, 1):
        current: list[_EditCounts] = [(row, 0, 0, row)]
        for column, observed_word in enumerate(observed, 1):
            if expected_word == observed_word:
                current.append(previous[column - 1])
                continue
            substitution = previous[column - 1]
            insertion = current[column - 1]
            deletion = previous[column]
            candidates = (
                (
                    substitution[0] + 1,
                    substitution[1] + 1,
                    substitution[2],
                    substitution[3],
                ),
                (
                    insertion[0] + 1,
                    insertion[1],
                    insertion[2] + 1,
                    insertion[3],
                ),
                (
                    deletion[0] + 1,
                    deletion[1],
                    deletion[2],
                    deletion[3] + 1,
                ),
            )
            current.append(min(candidates))
        previous = current
    distance, substitutions, insertions, deletions = previous[-1]
    return {
        "distance": distance,
        "substitutions": substitutions,
        "insertions": insertions,
        "deletions": deletions,
    }


def compare_speech_transcript(
    expected_text: str,
    observed_text: str,
    *,
    analysis_version: int = SPEECH_ROBUSTNESS_ASR_VERSION,
) -> _TranscriptComparison:
    """Return deterministic word-level content metrics for one transcript."""
    if type(analysis_version) is not int or analysis_version not in (2, 3):
        raise SpeechRobustnessAsrError("ASR comparison version is invalid")
    expected = _words(expected_text, normalize_numbers=analysis_version >= 3)
    observed = _words(observed_text, normalize_numbers=analysis_version >= 3)
    edits = _edit_counts(expected, observed)
    denominator = max(1, len(expected))
    return {
        "expected_word_count": len(expected),
        "observed_word_count": len(observed),
        "distance": edits["distance"],
        "substitutions": edits["substitutions"],
        "insertions": edits["insertions"],
        "deletions": edits["deletions"],
        "word_error_rate": round(edits["distance"] / denominator, 6),
        "missing_word_rate": round(edits["deletions"] / denominator, 6),
        "inserted_word_rate": round(edits["insertions"] / denominator, 6),
    }


class _WhisperTranscriber:
    _pipeline: Callable[..., object]

    def __init__(self, model_directory: Path, *, device: str = "cpu") -> None:
        try:
            from transformers import (
                AutoModelForSpeechSeq2Seq,
                AutoProcessor,
                pipeline,
            )

            processor = AutoProcessor.from_pretrained(
                model_directory, local_files_only=True
            )
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_directory, local_files_only=True
            )
            model.eval()
            self._pipeline = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                device=device,
            )
        except Exception as error:
            raise SpeechRobustnessAsrError(
                f"Unable to load local ASR model: {error}"
            ) from error

    @staticmethod
    def _input(payload: bytes) -> _AsrInput:
        try:
            pcm, rate = _read_pcm16(payload)
        except SpeechRobustnessCorpusError as error:
            raise SpeechRobustnessAsrError(
                f"Unable to decode robustness WAV for ASR: {error}"
            ) from error
        samples = pcm.astype(np.float32)
        samples /= 32768.0
        # Transformers 4.57.6 passes the source rate twice to torchaudio,
        # leaving non-16k audio unresampled. Supply Whisper's native rate.
        if rate != 16_000:
            samples = np.asarray(resample_poly(samples, 16_000, rate), dtype=np.float32)
        return {"array": samples, "sampling_rate": 16_000}

    @staticmethod
    def _text(result: object) -> str:
        text = result.get("text") if isinstance(result, dict) else None
        if not isinstance(text, str):
            raise SpeechRobustnessAsrError("ASR returned no transcript text")
        return text.strip()

    def __call__(self, payload: bytes) -> str:
        audio = self._input(payload)
        try:
            result = self._pipeline(
                audio,
                return_timestamps=True,
                generate_kwargs={"stopping_criteria": [_WhisperDecodeBudget(audio)]},
            )
        except WhisperDecodeLimit:
            raise
        except Exception as error:
            raise SpeechRobustnessAsrError(
                f"Unable to transcribe robustness WAV: {error}"
            ) from error
        return self._text(result)

    def transcribe_many(self, payloads: Sequence[bytes]) -> list[str]:
        # Mixed-rate clips need independent preprocessing and decoding budgets.
        return [self(payload) for payload in payloads]


def _text_field(document: JsonDocument, field: str, label: str) -> str:
    value = document.get(field)
    if not isinstance(value, str):
        raise SpeechRobustnessAsrError(f"{label} is invalid")
    return value


def _sample_records(value: object) -> list[_RobustnessSample]:
    if not isinstance(value, list):
        raise SpeechRobustnessAsrError("Robustness corpus samples are invalid")
    samples: list[_RobustnessSample] = []
    for value_record in value:
        if not _is_json_document(value_record):
            raise SpeechRobustnessAsrError("Robustness corpus sample is invalid")
        synthesis = value_record.get("synthesis")
        if not _is_json_document(synthesis):
            raise SpeechRobustnessAsrError("Robustness corpus synthesis is invalid")
        samples.append(
            {
                "workspace_id": _text_field(
                    value_record, "workspace_id", "Workspace ID"
                ),
                "queue_id": _text_field(value_record, "queue_id", "Queue ID"),
                "audio_sha256": _text_field(
                    value_record, "audio_sha256", "Audio checksum"
                ),
                "text_sha256": _text_field(
                    value_record, "text_sha256", "Text checksum"
                ),
                "human_label": _text_field(value_record, "human_label", "Human label"),
                "text": _text_field(value_record, "text", "Expected text"),
                "audio": _text_field(value_record, "audio", "Audio path"),
                "synthesis": synthesis,
            }
        )
    return samples


def _asr_record(value: object, *, version: int) -> _AsrRecord:
    if not _is_json_document(value):
        raise SpeechRobustnessAsrError("ASR record is invalid")
    expected_text = _text_field(value, "expected_text", "Expected text")
    observed_text = _text_field(value, "observed_text", "Observed text")
    comparison = compare_speech_transcript(
        expected_text, observed_text, analysis_version=version
    )
    if value.get("comparison") != comparison:
        raise SpeechRobustnessAsrError("ASR record comparison is invalid")
    return {
        "workspace_id": _text_field(value, "workspace_id", "Workspace ID"),
        "queue_id": _text_field(value, "queue_id", "Queue ID"),
        "audio_sha256": _text_field(value, "audio_sha256", "Audio checksum"),
        "text_sha256": _text_field(value, "text_sha256", "Text checksum"),
        "human_label": _text_field(value, "human_label", "Human label"),
        "provider": _text_field(value, "provider", "Provider"),
        "expected_text": expected_text,
        "observed_text": observed_text,
        "comparison": comparison,
    }


def _asr_records(value: object, *, version: int) -> list[_AsrRecord]:
    if not isinstance(value, list):
        raise SpeechRobustnessAsrError("ASR records are invalid")
    return [_asr_record(record, version=version) for record in value]


def _distribution(records: Sequence[_AsrRecord], metric: _RateMetric) -> JsonDocument:
    values = sorted(float(record["comparison"][metric]) for record in records)
    if not values:
        return {"count": 0, "mean": None, "median": None, "maximum": None}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 6),
        "median": round(median(values), 6),
        "maximum": round(values[-1], 6),
    }


def _summary(records: Sequence[_AsrRecord]) -> JsonDocument:
    labels: Counter[str] = Counter()
    providers: Counter[str] = Counter()
    by_label: dict[str, list[_AsrRecord]] = defaultdict(list)
    by_provider: dict[tuple[str, str], list[_AsrRecord]] = defaultdict(list)
    for record in records:
        label = record["human_label"]
        provider = record["provider"]
        labels[label] += 1
        providers[provider] += 1
        by_label[label].append(record)
        by_provider[(provider, label)].append(record)
    grouped = [(f"label:{label}", by_label[label]) for label in sorted(by_label)] + [
        (f"provider:{provider}:{label}", by_provider[(provider, label)])
        for provider, label in sorted(by_provider)
    ]
    groups = {
        key: {
            metric: _distribution(selected, metric)
            for metric in ("word_error_rate", "missing_word_rate", "inserted_word_rate")
        }
        for key, selected in grouped
    }
    return {
        "sample_count": len(records),
        "human_labels": dict(labels),
        "providers": dict(providers),
        "groups": groups,
    }


def _document_sha256(document: object) -> str:
    try:
        return canonical_document_sha256(document)
    except (TypeError, ValueError) as error:
        raise SpeechRobustnessAsrError(
            f"ASR evidence cannot be canonically hashed: {error}"
        ) from error


def _validate_document(document: object) -> JsonDocument:
    fields = {
        "schema",
        "schema_version",
        "report_id",
        "corpus_id",
        "corpus_schema_version",
        "asr",
        "policy",
        "records",
        "summary",
    }
    if not _is_json_document(document) or set(document) != fields:
        raise SpeechRobustnessAsrError("ASR robustness report shape is invalid")
    version = document["schema_version"]
    if (
        document.get("schema") != SPEECH_ROBUSTNESS_ASR_SCHEMA
        or type(version) is not int
        or version not in (2, 3)
        or type(document.get("corpus_schema_version")) is not int
        or document["corpus_schema_version"] not in (2, 3)
    ):
        raise SpeechRobustnessAsrError("ASR robustness report policy is invalid")
    policy = document["policy"]
    if (
        not _is_json_document(policy)
        or set(policy) != {"diagnostic_only", "automatic_rejection"}
        or policy["diagnostic_only"] is not True
        or policy["automatic_rejection"] is not False
    ):
        raise SpeechRobustnessAsrError("ASR robustness report policy is invalid")
    expected_id = _document_sha256(
        {key: value for key, value in document.items() if key != "report_id"}
    )
    if document.get("report_id") != expected_id:
        raise SpeechRobustnessAsrError("ASR robustness report identity is invalid")
    records = _asr_records(document.get("records"), version=version)
    if document.get("summary") != _summary(records):
        raise SpeechRobustnessAsrError("ASR robustness report summary is invalid")
    return document


def _progress_document(
    corpus_id: str,
    model_sha256: str,
    device: str,
    records: Sequence[_AsrRecord],
) -> JsonDocument:
    body: JsonDocument = {
        "schema": "vntts.speech-robustness-asr-progress",
        "schema_version": SPEECH_ROBUSTNESS_ASR_VERSION,
        "corpus_id": corpus_id,
        "model_sha256": model_sha256,
        "device": device,
        "records": records,
    }
    return {**body, "progress_id": _document_sha256(body)}


def _load_progress(
    path: Path | None,
    *,
    corpus_id: str,
    model_sha256: str,
    device: str,
    samples: Sequence[_RobustnessSample],
) -> list[_AsrRecord]:
    if path is None or not path.exists():
        return []
    try:
        document = decode_json(read_regular_text(path, encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SpeechRobustnessAsrError(
            f"Unable to load ASR progress: {error}"
        ) from error
    if _is_json_document(document) and document.get("schema_version") == 1:
        raise SpeechRobustnessAsrError(
            "ASR progress predates corrected audio resampling; "
            "rerun with a new progress file"
        )
    if _is_json_document(document) and document.get("schema_version") == 2:
        raise SpeechRobustnessAsrError(
            "ASR progress predates numeric transcript normalization; "
            "rerun with a new progress file"
        )
    expected = {
        "schema",
        "schema_version",
        "corpus_id",
        "model_sha256",
        "device",
        "records",
        "progress_id",
    }
    if (
        not _is_json_document(document)
        or set(document) != expected
        or document.get("schema") != "vntts.speech-robustness-asr-progress"
        or not has_schema_version(document, SPEECH_ROBUSTNESS_ASR_VERSION)
        or document.get("corpus_id") != corpus_id
        or document.get("model_sha256") != model_sha256
        or document.get("device") != device
        or document.get("progress_id")
        != _document_sha256(
            {key: value for key, value in document.items() if key != "progress_id"}
        )
    ):
        raise SpeechRobustnessAsrError("ASR progress authority is invalid")
    records = _asr_records(
        document.get("records"), version=SPEECH_ROBUSTNESS_ASR_VERSION
    )
    if len(records) > len(samples):
        raise SpeechRobustnessAsrError("ASR progress authority is invalid")
    for record, sample in zip(records, samples, strict=False):
        if (
            record["workspace_id"] != sample["workspace_id"]
            or record["queue_id"] != sample["queue_id"]
            or record["audio_sha256"] != sample["audio_sha256"]
            or record["text_sha256"] != sample["text_sha256"]
            or record["expected_text"] != sample["text"]
            or record["human_label"] != sample["human_label"]
            or record["provider"]
            != str(sample["synthesis"].get("provider") or "unknown")
        ):
            raise SpeechRobustnessAsrError("ASR progress record authority is invalid")
    return records


def _transcribe_batch(
    corpus_directory: Path,
    batch: Sequence[_RobustnessSample],
    transcribe: _Transcriber | None,
) -> list[_AsrRecord]:
    payloads: list[bytes] = []
    for sample in batch:
        try:
            audio = capture_authority_file(
                corpus_directory / sample["audio"],
                "robustness ASR audio",
                root=corpus_directory,
            )
        except AuthoringAuthorityError as error:
            raise SpeechRobustnessAsrError(str(error)) from error
        if audio.sha256 != sample["audio_sha256"]:
            raise SpeechRobustnessAsrError(
                "Robustness ASR audio changed after corpus validation"
            )
        payloads.append(audio.payload)
    if isinstance(transcribe, _BatchTranscriber):
        observed_texts = transcribe.transcribe_many(payloads)
    elif transcribe is not None:
        observed_texts = [transcribe(payloads[0])]
    else:
        raise SpeechRobustnessAsrError("ASR transcriber is unavailable")
    if (
        not isinstance(observed_texts, Sequence)
        or isinstance(observed_texts, (str, bytes))
        or len(observed_texts) != len(batch)
        or not all(isinstance(value, str) for value in observed_texts)
    ):
        raise SpeechRobustnessAsrError("ASR transcriber returned invalid batch text")
    records: list[_AsrRecord] = []
    for sample, observed in zip(batch, observed_texts, strict=True):
        records.append(
            {
                "workspace_id": sample["workspace_id"],
                "queue_id": sample["queue_id"],
                "audio_sha256": sample["audio_sha256"],
                "text_sha256": sample["text_sha256"],
                "human_label": sample["human_label"],
                "provider": str(sample["synthesis"].get("provider") or "unknown"),
                "expected_text": sample["text"],
                "observed_text": observed,
                "comparison": compare_speech_transcript(sample["text"], observed),
            }
        )
    return records


@publication_errors(SpeechRobustnessAsrError)
def build_speech_robustness_asr_report(
    corpus_directory: str | Path,
    model_directory: str | Path,
    *,
    device: str = "cpu",
    transcriber: _Transcriber | None = None,
    progress_path: str | Path | None = None,
) -> SpeechRobustnessAsrReport:
    """Transcribe a v2 corpus and compare exact requested/observed words."""
    try:
        corpus = load_speech_robustness_corpus(corpus_directory)
    except SpeechRobustnessCorpusError as error:
        raise SpeechRobustnessAsrError(str(error)) from error
    corpus_schema_version = corpus.document.get("schema_version")
    if not isinstance(corpus_schema_version, int) or corpus_schema_version < 2:
        raise SpeechRobustnessAsrError(
            "ASR comparison requires a v2 robustness corpus with exact text"
        )
    samples = _sample_records(corpus.document.get("samples"))
    model = Path(model_directory).expanduser().resolve()
    try:
        model_sha256 = sha256_control_path(model)
    except BulkGenerationError as error:
        raise SpeechRobustnessAsrError(str(error)) from error
    progress = (
        None if progress_path is None else Path(progress_path).expanduser().resolve()
    )
    if progress is not None:
        for directory, label in ((corpus.directory, "corpus"), (model, "model")):
            if progress.is_relative_to(directory):
                raise SpeechRobustnessAsrError(
                    f"ASR progress must be outside the immutable {label} directory"
                )
    records = _load_progress(
        progress,
        corpus_id=corpus.corpus_id,
        model_sha256=model_sha256,
        device=device,
        samples=samples,
    )
    remaining = samples[len(records) :]
    transcribe = transcriber
    if remaining and transcribe is None:
        transcribe = _WhisperTranscriber(model, device=device)
    batch_size = 8 if isinstance(transcribe, _BatchTranscriber) else 1
    for offset in range(0, len(remaining), batch_size):
        batch = remaining[offset : offset + batch_size]
        records.extend(_transcribe_batch(corpus.directory, batch, transcribe))
        if progress is not None:
            progress.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                progress,
                _progress_document(corpus.corpus_id, model_sha256, device, records),
                sort_keys=True,
            )
    try:
        if sha256_control_path(model) != model_sha256:
            raise SpeechRobustnessAsrError("ASR model changed during evaluation")
        if (
            load_speech_robustness_corpus(corpus.directory).corpus_id
            != corpus.corpus_id
        ):
            raise SpeechRobustnessAsrError(
                "Robustness corpus changed during evaluation"
            )
    except (BulkGenerationError, SpeechRobustnessCorpusError) as error:
        raise SpeechRobustnessAsrError(str(error)) from error
    body: JsonDocument = {
        "schema": SPEECH_ROBUSTNESS_ASR_SCHEMA,
        "schema_version": SPEECH_ROBUSTNESS_ASR_VERSION,
        "corpus_id": corpus.corpus_id,
        "corpus_schema_version": corpus_schema_version,
        "asr": {
            "model_directory": model.name,
            "model_sha256": model_sha256,
            "device": device,
            "decoding": "deterministic_greedy_default",
        },
        "policy": {"diagnostic_only": True, "automatic_rejection": False},
        "records": records,
        "summary": _summary(records),
    }
    document: JsonDocument = {
        **body,
        "report_id": _document_sha256(body),
    }
    validated = _validate_document(document)
    return SpeechRobustnessAsrReport(
        _text_field(validated, "report_id", "Report ID"),
        validated,
        corpus.directory,
        model,
    )


@publication_errors(SpeechRobustnessAsrError)
def write_speech_robustness_asr_report(
    report: SpeechRobustnessAsrReport, output_path: str | Path
) -> Path:
    """Publish one immutable ASR report without replacing existing evidence."""
    if not isinstance(report, SpeechRobustnessAsrReport):
        raise SpeechRobustnessAsrError(
            "ASR report publication requires validated corpus authority"
        )
    output = no_replace_destination(output_path)
    for directory, label in (
        (report.corpus_directory, "corpus"),
        (report.model_directory, "model"),
    ):
        if output.is_relative_to(directory):
            raise SpeechRobustnessAsrError(
                f"ASR report must be outside the immutable {label} directory"
            )
    document = report.document
    _validate_document(document)
    try:
        return write_json_document_no_replace(
            output, document, "speech robustness ASR report"
        )
    except AuthoringAuthorityError as error:
        raise SpeechRobustnessAsrError(str(error)) from error


__all__ = [
    "SPEECH_ROBUSTNESS_ASR_SCHEMA",
    "SPEECH_ROBUSTNESS_ASR_VERSION",
    "SpeechRobustnessAsrError",
    "SpeechRobustnessAsrReport",
    "build_speech_robustness_asr_report",
    "compare_speech_transcript",
    "write_speech_robustness_asr_report",
]
