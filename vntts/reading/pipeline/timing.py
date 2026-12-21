"""Immutable public counters and timing origins for one playback attempt."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LivePipelineMetrics:
    captured_frames: int = 0
    replaced_frames: int = 0
    recognized_frames: int = 0
    reused_frames: int = 0
    speech_queue_depth: int = 0
    max_speech_queue_depth: int = 0
    last_capture_at: float | None = None
    last_ocr_at: float | None = None
    last_ocr_capture_at: float | None = None
    last_ocr_capture_id: str | None = None
    last_ocr_frame_version: int | None = None
    last_route_capture_at: float | None = None
    last_route_capture_id: str | None = None
    last_route_frame_version: int | None = None
    last_route_ocr_at: float | None = None
    last_route_kind: str | None = None
    last_sentence_ready_at: float | None = None
    last_synthesis_at: float | None = None
    last_playback_at: float | None = None
    last_auto_advance_at: float | None = None
    last_auto_advance_dispatched_at: float | None = None
    last_text_visible_at: float | None = None
    last_ocr_stable_at: float | None = None
    last_speaker_resolved_at: float | None = None
    last_generation_started_at: float | None = None
    last_first_pcm_at: float | None = None
    last_first_pcm_generation: int | None = None
    last_canonical_full_text_at: float | None = None
    last_canonical_full_text_generation: int | None = None
    last_playback_started_at: float | None = None
    last_playback_completed_at: float | None = None


@dataclass(slots=True)
class SpeechTiming:
    generation: int
    visible: float | None
    stable: float | None
    generation_started: float | None = None
    playback_started: float | None = None
    canonical_full: float | None = None

    def delays(self, occurred_at: float) -> dict[str, int]:
        origins = {
            "from_text_visible_ms": self.visible,
            "from_ocr_stable_ms": self.stable,
            "from_generation_started_ms": self.generation_started,
            "from_playback_started_ms": self.playback_started,
            "from_canonical_full_text_ms": self.canonical_full,
        }
        return {
            name: round((occurred_at - origin) * 1000)
            for name, origin in origins.items()
            if origin is not None and origin <= occurred_at
        }
