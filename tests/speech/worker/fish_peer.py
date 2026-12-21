"""Fish process fixture. Keep the parent Stories and desktop imports out of the worker."""

import json
import os
from types import SimpleNamespace

import numpy as np

from vntts.speech.backends.fish.backend import FishTTSVoiceRouterBackend
from vntts.speech.backends.streaming import StreamingVoiceRouterBackend
from vntts.speech.synthesis import (
    SynthesisChunk,
    SynthesisChunkStream,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisResult,
    SynthesisTiming,
)
from vntts.speech.worker.server import worker_main


class _SyntheticFish(FishTTSVoiceRouterBackend):
    def __init__(self, registry, *, startup_stage=None, **options):
        StreamingVoiceRouterBackend.__init__(
            self,
            registry,
            model_factory=lambda *a, **k: SimpleNamespace(sample_rate=16000),
            **options,
        )
        if startup_stage:
            startup_stage("load-model")
        self.preview_cancelled = False

    def render(self, request):
        def generate():
            pcm = np.ones((1600, 1), dtype=np.float32)
            yield SynthesisChunk(pcm, self.sample_rate, 0, 1.0)
            if request.text == "Interrupt this preview.":
                self.preview_cancelled = request.cancellation.wait(5)
            return SynthesisResult(
                pcm,
                self.sample_rate,
                SynthesisCompletion.CANCELLED
                if request.cancellation_requested()
                else SynthesisCompletion.COMPLETE,
                SynthesisLimits(None, None),
                SynthesisTiming(1.0, 2.0),
                SynthesisDiagnostics(
                    self.name, "fresh-generation", "stable", 0, 1, len(pcm)
                ),
            )

        return SynthesisChunkStream(generate())

    def synthesis_key(self, request):
        if request.text == "Fail after binding.":
            raise RuntimeError("Key unavailable")
        return json.dumps(
            {
                "pid": os.getpid(),
                "cancelled": self.preview_cancelled,
                "cache": str(self.persistent_audio_cache.directory),
                "entries": self.persistent_audio_cache.max_entries,
                "bound": self.persistent_cache_keys.cache
                is self.persistent_audio_cache,
                "transcript": self.registry.voices["actor"].reference_transcript,
                "narrator": self.narrator_reference,
            }
        )


if __name__ == "__main__":
    raise SystemExit(
        worker_main(
            backend_classes={"fish-s2-pro": _SyntheticFish},
            required_modules={"fish-s2-pro": ()},
        )
    )
