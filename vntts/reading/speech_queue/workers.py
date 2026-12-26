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

    def prepare(self, chunk: SpeechChunk) -> object | None:
        reader = self._reader
        token = audio_lifecycle_context.set(reader.pipeline.chunk_context(chunk))
        try:
            return self._prepare(chunk)
        finally:
            audio_lifecycle_context.reset(token)

    def _prepare(self, chunk: SpeechChunk) -> object | None:
        reader = self._reader
        if not reader.playback.wait_until_playable(chunk):
            return None
        chunk_id = chunk.chunk_id
        with reader.state_lock:
            if not reader.playback.is_allowed_locked(chunk):
                return None
            prepared_ids = reader.speech.prepared_ids_locked(chunk.generation)
            # Page and document rows are emitted together with unique ordinals.
            # Only incremental OCR can deliver the same part in another frame.
            claim = None if chunk.screen_page or chunk.one_shot else chunk_id
            duplicate = claim is not None and claim in prepared_ids
            if not duplicate:
                if claim is not None:
                    prepared_ids.add(claim)
                started = reader.pipeline.preparing_locked(chunk)
        if duplicate:
            reader.pipeline.report(
                "duplicate-chunk-suppressed",
                chunk.generation,
                monotonic(),
                chunk_id=chunk.chunk_id,
                chunk_ordinal=chunk.ordinal,
                chunk_characters=len(chunk.text),
            )
            return None
        reader.pipeline.report("generation-start", chunk.generation, started)
        for attempt in (1, 2):
            if not reader.playback.wait_until_playable(chunk):
                break
            try:
                return reader.prepare_chunk(chunk)
            except Exception as error:
                reader._report_worker_error(error)
            if attempt == 1 and reader.playback.wait_until_playable(chunk):
                reader.pipeline.report(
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
            if claim is not None:
                prepared_ids.discard(claim)
            if (
                attempt != 2
                or chunk.screen_page
                or not reader.playback.is_allowed_locked(chunk)
                or chunk.generation != reader.active_generation
            ):
                return None
            reader.advance.block_generation(
                chunk.generation,
                "Audio preparation failed after retry; restart reading to retry this dialogue",
            )
            report = reader.pipeline.event_locked(
                "auto-advance-withheld",
                chunk.generation,
                attempt=2,
                outcome="failed",
                reason="audio-preparation-failed",
                chunk_id=chunk_id,
            )
            notify = reader.advance.state_report_locked(
                "preparation-failed", chunk.generation, 2
            )
        report()
        notify()
        return None

    def play(self, chunk: SpeechChunk, prepared: object) -> None:
        reader = self._reader
        token = audio_lifecycle_context.set(reader.pipeline.chunk_context(chunk))
        admission_token = pcm_admission_context.set(
            PcmAdmission(lambda: reader.speech.corrections.claim_first_pcm(chunk))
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
        playback = reader.playback
        started = playback.begin_dispatch(chunk)
        if started is None:
            return

        def playback_started() -> None:
            playback.start_output(chunk)

        completed = False
        try:
            reader.pipeline.report(
                "playback-start",
                chunk.generation,
                started,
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
                reader.pipeline.prepared_pcm(chunk)

            if not playback.wait_until_playable(chunk):
                return
            with observe_playback_start(playback_started):
                completed = reader.play_prepared(chunk, prepared) is not False
        except PcmAdmissionRejected:
            pass
        except Exception as error:
            reader._report_worker_error(error)
        finally:
            ended = playback.end_dispatch(chunk, completed=completed)
            reader.pipeline.report(
                "playback-completion",
                chunk.generation,
                ended,
                chunk_id=chunk.chunk_id,
                chunk_ordinal=chunk.ordinal,
                chunk_characters=len(chunk.text),
            )
