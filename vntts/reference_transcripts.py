"""Choose the words spoken in one original voice reference, independently of previews."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from durable_file import atomic_write_json

from vntts.application_directories import get_local_data_directory
from vntts.games.reverse1999 import extractor_available
from vntts.path_safety import read_regular_text
from vntts.speech.asr_model import WHISPER_TINY_EN
from vntts.speech.content_advice import normalize_speech_text, transcript_discrepancy

if TYPE_CHECKING:
    from vntts.pregeneration.jobs.voices import Cancellation
    from vntts.pregeneration.playback.audition import VoiceAuditionReference
    from vntts.speech.voice_candidate import VoiceCandidate


TRANSCRIPT_BACKENDS = frozenset({"fish-s2-pro", "qwen-tts"})


class ReferenceTranscriber:
    """Share one local English recognizer within one editor or story plan."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._whisper: Callable[[bytes], str] | None = None

    def draft(
        self,
        read_original: Callable[[], VoiceAuditionReference | None],
        cancel_event: threading.Event,
    ) -> str | None:
        def audio() -> bytes | None:
            reference = read_original()
            return reference.payload if reference is not None else None

        return self._transcribe(audio, cancel_event)

    def recognize(
        self, payload: bytes, cancel_event: Cancellation | None
    ) -> str | None:
        """An optional original-speech check must not block synthesis on ASR failure."""
        from vntts.speech.whisper import AsrError

        try:
            return self._transcribe(lambda: payload, cancel_event or threading.Event())
        except AsrError:
            return None

    def _transcribe(
        self, read_original: Callable[[], bytes | None], cancel_event: Cancellation
    ) -> str | None:
        # Native loading and inference cannot be interrupted. A replacement
        # request waits here off the UI thread and reuses the loaded model.
        with self._lock:
            if cancel_event.is_set():
                return None
            if self._whisper is None:
                from vntts.speech.asr_model import (
                    ManagedAsrModelError,
                    resolve_managed_asr_model,
                )

                try:
                    model = resolve_managed_asr_model()
                except ManagedAsrModelError:
                    return None
                from vntts.speech.whisper import WhisperTranscriber

                self._whisper = WhisperTranscriber(model)
            if cancel_event.is_set():
                return None
            reference = read_original()
            if reference is None or cancel_event.is_set():
                return None
            return self._whisper(reference)


def _cache_path(digest: str) -> Path:
    key = hashlib.sha256(
        f"pcm16-en-v1:{WHISPER_TINY_EN.tree_sha256}:{digest}".encode()
    ).hexdigest()
    return (
        get_local_data_directory()
        / "pregeneration"
        / "voice-auditions"
        / "original-transcripts"
        / f"{key}.json"
    )


def cached_observation(digest: str) -> str | None:
    try:
        text = json.loads(read_regular_text(_cache_path(digest), encoding="utf-8"))
    except OSError, ValueError:
        return None
    return text if isinstance(text, str) else None


def _matching_subtitle(subtitle: str, observed: str, seconds: float | None) -> bool:
    expected_words = normalize_speech_text(subtitle)
    heard_words = normalize_speech_text(observed)
    if "".join(expected_words) == "".join(heard_words):
        return True
    has_extractor = extractor_available()
    if has_extractor:
        from r1999extractor.source_audio_matching import (
            _expand_contraction,
            classify_source_audio_text,
        )

        if classify_source_audio_text(subtitle, observed)[0] == "full":
            return True
    # A short cue can cover just a few words of a longer on-screen subtitle.
    # Require supporting speech evidence as well as an implausibly fast reading.
    if (
        seconds
        and len(expected_words) > 5 * seconds
        and len(expected_words) >= 2 * len(heard_words)
        and len(expected_words) - len(heard_words) >= 2
    ):
        return False

    if has_extractor:
        subtitle = " ".join(
            part for word in expected_words for part in _expand_contraction(word)
        )
        observed = " ".join(
            part for word in heard_words for part in _expand_contraction(word)
        )
    difference = transcript_discrepancy(subtitle, observed)
    return difference["status"] != "material"


def choose_reference_text(
    subtitles: Sequence[str], observed: str | None, seconds: float | None
) -> str | None:
    """Preserve game spelling and punctuation unless the speech clearly differs."""
    if not observed or not normalize_speech_text(observed):
        if len(subtitles) != 1:
            return None
        # Do not feed a whole sentence as the words of a brief non-verbal cue.
        count = len(normalize_speech_text(subtitles[0]))
        if seconds and count > max(4, 5 * seconds):
            return None
        return subtitles[0]
    matches = [
        text for text in subtitles if _matching_subtitle(text, observed, seconds)
    ]
    if len(matches) > 1:
        exact = [
            text
            for text in matches
            if normalize_speech_text(text) == normalize_speech_text(observed)
        ]
        return exact[0] if len(exact) == 1 else None
    if len(matches) == 1:
        return matches[0]
    return observed.strip() if not matches else None


def resolve_candidate_transcript(
    candidate: VoiceCandidate,
    read_original: Callable[[], bytes | None],
    *,
    cancellation: Cancellation | None = None,
    transcriber: ReferenceTranscriber | None = None,
) -> VoiceCandidate:
    """Resolve a selected candidate off the UI thread, never the whole catalog."""
    subtitles = candidate.source_excerpts
    if candidate.reference_transcript is not None or not subtitles:
        return candidate
    from vntts.games.reverse1999.reference_story import is_voiced_story_reference

    if len(subtitles) == 1 and is_voiced_story_reference(
        candidate.source_line_ids, candidate.source_bank, subtitles[0]
    ):
        return replace(candidate, reference_transcript=subtitles[0])
    digest = candidate.reference_sha256s[0] if candidate.reference_sha256s else None
    observed = cached_observation(digest) if digest else None
    if observed is None and not (cancellation and cancellation.is_set()):
        payload = read_original()
        if payload is not None:
            actual = hashlib.sha256(payload).hexdigest()
            if digest and digest != actual:
                raise ValueError("The original voice reference changed")
            if digest is None:
                observed = cached_observation(actual)
            if observed is None:
                reader = transcriber or ReferenceTranscriber()
                observed = reader.recognize(payload, cancellation)
                if observed and normalize_speech_text(observed):
                    try:
                        path = _cache_path(actual)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        atomic_write_json(path, observed)
                    except OSError:
                        logging.getLogger(__name__).warning(
                            "Could not cache reference speech"
                        )
    if cancellation and cancellation.is_set():
        return candidate
    text = choose_reference_text(
        subtitles,
        observed,
        candidate.first_reference_duration_seconds
        or candidate.reference_duration_seconds,
    )
    return replace(candidate, reference_transcript=text)
