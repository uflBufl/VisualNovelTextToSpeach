"""Work run by the preparation and playback executors."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

from vntts.audio.control import (
    PcmAdmission,
    PcmAdmissionRejected,
    pcm_admission_context,
    playback_pause_context,
)
from vntts.audio.lifecycle import audio_lifecycle_context
from vntts.audio.observer import observe_playback_start

if TYPE_CHECKING:
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.tracking import SpeechChunk


class SpeechWorkers:
    def __init__(self, reader: LiveDialogReader) -> None:
        self._reader = reader
        self.prepared_ids: set[str] = set()

    def prepare(self, chunk: SpeechChunk) -> object | None:
        reader = self._reader
        token = audio_lifecycle_context.set(reader._chunk_context(chunk))
        try:
            return self._prepare(chunk)
        finally:
            audio_lifecycle_context.reset(token)

    def _prepare(self, chunk: SpeechChunk) -> object | None:
        reader = self._reader
        if not reader.wait_until_playable(chunk):
            return None
        chunk_id = chunk.chunk_id
        with reader.state_lock:
            if not reader.is_playback_current(chunk):
                return None
            duplicate = chunk_id is not None and chunk_id in self.prepared_ids
            if not duplicate:
                if chunk_id is not None:
                    self.prepared_ids.add(chunk_id)
                reader._record_speech_metrics_locked(generation_started=True)
        if duplicate:
            reader._report_pipeline_event(
                "duplicate-chunk-suppressed",
                chunk.generation,
                monotonic(),
                chunk_id=chunk.chunk_id,
                chunk_ordinal=chunk.ordinal,
                chunk_characters=len(chunk.text),
            )
            return None
        reader._report_pipeline_event("generation-start", chunk.generation, monotonic())
        for attempt in (1, 2):
            if not reader.wait_until_playable(chunk):
                break
            try:
                return reader.prepare_chunk(chunk)
            except Exception as error:
                reader._report_worker_error(error)
            if attempt == 1 and reader.wait_until_playable(chunk):
                reader._report_pipeline_event(
                    "generation-start",
                    chunk.generation,
                    attempt=2,
                    outcome="retrying",
                    chunk_id=chunk_id,
                )
                continue
            break

        with reader.state_lock:
            if chunk.run_id not in (None, reader.run_id):
                return None
            if chunk_id is not None:
                self.prepared_ids.discard(chunk_id)
            if (
                attempt != 2
                or not reader.is_playback_current(chunk)
                or chunk.generation != reader.active_generation
            ):
                return None
            reader.advance.block_generation(
                chunk.generation,
                "Audio preparation failed after retry; restart reading to retry this dialogue",
            )
        reader._report_pipeline_event(
            "auto-advance-withheld",
            chunk.generation,
            attempt=2,
            outcome="failed",
            reason="audio-preparation-failed",
            chunk_id=chunk_id,
        )
        reader.advance.report_state("preparation-failed", chunk.generation, 2)
        return None

    def play(self, chunk: SpeechChunk, prepared: object) -> None:
        reader = self._reader
        token = audio_lifecycle_context.set(reader._chunk_context(chunk))
        admission_token = pcm_admission_context.set(
            PcmAdmission(lambda: reader.claim_first_pcm(chunk))
        )
        pause_token = playback_pause_context.set(reader.playback_pause)
        try:
            self._play(chunk, prepared)
        finally:
            playback_pause_context.reset(pause_token)
            pcm_admission_context.reset(admission_token)
            audio_lifecycle_context.reset(token)

    def _play(self, chunk: SpeechChunk, prepared: object) -> None:
        from vntts.audio.playback import PreparedPlayback
        from vntts.reading.audio_routes import (
            GeneratedAudioRoute,
            LiveFallbackRoute,
            LiveTTSRoute,
            SourceAudioRoute,
        )

        reader = self._reader
        if not reader.wait_until_playable(chunk):
            return
        with reader.state_lock:
            if not reader.is_playback_current(chunk):
                return
            reader.current_chunk = chunk
            reader.last_spoken_chunk = chunk
            metrics = reader.pipeline_metrics
            reader.current_chunk_pipeline_origins = {
                "from_text_visible_ms": metrics.last_text_visible_at,
                "from_ocr_stable_ms": metrics.last_ocr_stable_at,
                "from_generation_started_ms": metrics.last_generation_started_at,
                "from_playback_started_ms": monotonic(),
                "from_canonical_full_text_ms": (
                    metrics.last_canonical_full_text_at
                    if metrics.last_canonical_full_text_generation == chunk.generation
                    else None
                ),
            }
            reader._record_speech_metrics_locked(playback_started=True)
        reader._report_pipeline_event(
            "playback-start",
            chunk.generation,
            measurement="dispatch",
            timing_provenance="measured",
        )
        if reader.first_pcm_on_prepare and not isinstance(
            prepared,
            (
                GeneratedAudioRoute,
                LiveFallbackRoute,
                LiveTTSRoute,
                SourceAudioRoute,
                PreparedPlayback,
            ),
        ):
            reader._report_pipeline_event(
                "first-pcm",
                chunk.generation,
                monotonic(),
                chunk_id=chunk.chunk_id,
                chunk_ordinal=chunk.ordinal,
                chunk_characters=len(chunk.text),
            )

        def playback_started() -> None:
            reader.record_playback_start(chunk)

        completed = False
        try:
            if not reader.wait_until_playable(chunk):
                return
            with observe_playback_start(playback_started):
                completed = reader.play_prepared(chunk, prepared) is not False
        except PcmAdmissionRejected:
            pass
        except Exception as error:
            reader._report_worker_error(error)
        finally:
            if completed:
                reader.wait_until_playable(chunk)
            with reader.state_lock:
                reader._record_speech_metrics_locked(playback_completed=True)
                if reader.current_chunk is chunk:
                    # A short line can finish between two UI refreshes.
                    if completed and reader.is_playback_current(chunk):
                        reader.last_completed_chunk = chunk
                        if reader.reading_session is not None:
                            reader.reading_session.finish_part(chunk)
                    reader.current_chunk = None
                    reader.current_chunk_pipeline_origins = None
            reader.finish_audible_playback(chunk)
            reader._report_pipeline_event(
                "playback-completion",
                chunk.generation,
                monotonic(),
                chunk_id=chunk.chunk_id,
                chunk_ordinal=chunk.ordinal,
                chunk_characters=len(chunk.text),
            )
