"""Publish original-speech decisions using the application's local Parakeet model."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from durable_file import atomic_write_json
from r1999extractor import source_audio_semantics as cues
from r1999extractor.source_audio_duration import _audio_resolution
from r1999extractor.source_audio_matching import classify_source_audio_text
from r1999extractor.source_audio_policy import apply_main_story_source_audio_policy
from r1999extractor.source_audio_progress import (
    SourceAudioProgressCallback,
    report_source_audio_progress,
)
from r1999extractor.wwise import resolve_decoder
from vntts_artifacts.story_index import StoryIndexDocument, load_story_index_document

from vntts.document_identity import canonical_document_sha256, sha256_file
from vntts.path_safety import read_regular_bytes
from vntts.source_audio_semantics import (
    BOUNDED_SEMANTIC_EVIDENCE_METHOD,
    SEMANTIC_EVIDENCE_PREPROCESSING,
    SEMANTIC_EVIDENCE_SCHEMA,
    SEMANTIC_EVIDENCE_VERSION,
    SOURCE_AUDIO_COMPARISON,
    SourceAudioSemanticEvidenceError,
    normalize_semantic_text,
    semantic_text_sha256,
    validate_source_audio_semantic_evidence,
)
from vntts.speech.asr_model import PARAKEET_V3
from vntts.speech.managed_model_installation import model_tree_sha256


def _cached_transcript(path: Path, key: str) -> str | None:
    try:
        record = json.loads(read_regular_bytes(path))
    except OSError, ValueError:
        return None
    if isinstance(record, dict) and isinstance(text := record.get("text"), str):
        if record.get("checksum") == canonical_document_sha256([key, text]):
            return text
    return None


def publish_source_audio_semantic_evidence(
    story_index: Path,
    bank_index: Path,
    evidence_output: Path,
    story_output: Path,
    model_directory: Path,
    *,
    model_digest: str,
    chapters: Sequence[str],
    decoder: str,
    cache_dir: Path | None,
    transcriber: Callable[[bytes], str],
    progress: SourceAudioProgressCallback | None,
) -> StoryIndexDocument:
    """Bind the recognized text to exact installed media and the model snapshot.

    The extractor provides the media and story format helpers. Its bundled ASR
    publisher fixes both the recognizer identity and the policy on empty cues.
    """
    if story_output.exists() or evidence_output.exists():
        raise SourceAudioSemanticEvidenceError(
            "Source analysis requires new output files"
        )
    source_digest = sha256_file(story_index)
    story = load_story_index_document(story_index)
    locale = str(story.metadata["language"])
    records = [line.to_record() for line in story.records]
    apply_main_story_source_audio_policy(dict(story.metadata), records)
    candidates = [
        record
        for record in records
        if (not chapters or record.get("chapter") in chapters)
        and cues._is_unknown_timed_source_cue(record)
    ]
    total = len(candidates)
    report_source_audio_progress(progress, "semantics", 0, total)
    if not candidates:
        raise SourceAudioSemanticEvidenceError("No unknown timed source cues to check")

    resolver = cues._load_resolver(bank_index)
    decoder_path = Path(resolve_decoder(decoder))
    decoder_digest = sha256_file(decoder_path)
    model = {
        "kind": "parakeet",
        "snapshot": PARAKEET_V3.model_id,
        "sha256": model_digest,
        "device": "cpu",
        "decoding": "tdt_greedy",
        "preprocessing": SEMANTIC_EVIDENCE_PREPROCESSING,
        "comparison": SOURCE_AUDIO_COMPARISON,
    }
    # The recognizer sees only the waveform. Reuse a transcription across
    # subtitles, then classify it separately for each displayed text.
    transcripts: dict[str, str] = {}
    pending: dict[Path, dict[str, str]] = {}
    entries: dict[tuple[str, str, str], dict[str, object]] = {}
    lines: dict[tuple[str, str, str], list[str]] = {}
    hits = calls = 0
    for index, record in enumerate(candidates, 1):
        line_id, media_id, media_hash, text_hash, normalized_hash = (
            cues._record_identity(record)
        )
        resolution = _audio_resolution(record)
        media = resolver.read_single_available_media(resolution) if resolution else None
        if (
            media is None
            or media[0] != media_id
            or hashlib.sha256(media[1]).hexdigest() != media_hash
        ):
            raise SourceAudioSemanticEvidenceError(
                f"Timed source media changed for {line_id}"
            )

        if media_hash not in transcripts:
            key = canonical_document_sha256([model, decoder_digest, media_hash])
            path = cache_dir / "semantics" / f"{key}.json" if cache_dir else None
            observed = _cached_transcript(path, key) if path else None
            if observed is None:
                wav = cues._decode_wem(media[1], media_id, str(decoder_path))
                observed = transcriber(wav).strip()
                calls += 1
                if not normalize_semantic_text(observed):
                    observed = ""
                if path and observed:
                    pending[path] = {
                        "text": observed,
                        "checksum": canonical_document_sha256([key, observed]),
                    }
            else:
                hits += 1
            transcripts[media_hash] = observed

        identity = media_hash, normalized_hash, text_hash
        if identity not in entries:
            observed = transcripts[media_hash]
            verdict, reason = classify_source_audio_text(
                record["text"], observed, locale=locale
            )
            entry: dict[str, object] = {
                "locale": locale,
                "media_id": media_id,
                "media_sha256": media_hash,
                "displayed_text_sha256": text_hash,
                "normalized_displayed_text_sha256": normalized_hash,
                "normalized_expected_text": normalize_semantic_text(record["text"]),
                "observed_transcript": observed,
                "normalized_observed_text_sha256": semantic_text_sha256(observed),
                "verdict": verdict,
                "reason": reason if observed else "asr-no-transcript",
                "method": BOUNDED_SEMANTIC_EVIDENCE_METHOD,
                "model_sha256": model_digest,
            }
            entry["entry_id"] = canonical_document_sha256(entry)
            entries[identity] = entry
            lines[identity] = []
        lines[identity].append(line_id)
        report_source_audio_progress(progress, "semantics", index, total)

    authority: dict[str, object] = {
        "schema": SEMANTIC_EVIDENCE_SCHEMA,
        "schema_version": SEMANTIC_EVIDENCE_VERSION,
        "locale": locale,
        "source_story_index_sha256": source_digest,
        "model": model,
        "entries": [
            {**entries[key], "source_line_ids": sorted(lines[key])}
            for key in sorted(entries)
        ],
    }
    authority["evidence_id"] = canonical_document_sha256(authority)
    authority["generated_at"] = datetime.now(UTC).isoformat()
    validate_source_audio_semantic_evidence(authority)
    if (
        source_digest != sha256_file(story_index)
        or model_digest != model_tree_sha256(model_directory)
        or decoder_digest != sha256_file(decoder_path)
    ):
        raise SourceAudioSemanticEvidenceError(
            "Source inputs changed during transcription"
        )

    report_source_audio_progress(progress, "semantics", total, total, "publishing")
    for path, cached in pending.items():
        with suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, cached, sort_keys=True)
    evidence_output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(evidence_output, authority, sort_keys=True)
    return cast(
        StoryIndexDocument,
        cues._annotate_validated_story_index_source_audio_semantics(
            story,
            authority,
            evidence_output,
            story_output,
            chapters=chapters,
            cache_hits=hits,
            asr_calls=calls,
        ),
    )
