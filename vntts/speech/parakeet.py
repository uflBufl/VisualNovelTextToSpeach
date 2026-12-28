"""Local Parakeet TDT transcription for offline speech checks."""

from pathlib import Path

from vntts.speech.asr import ASR_SAMPLE_RATE, AsrError, asr_samples


class ParakeetTranscriber:
    def __init__(self, model_directory: Path) -> None:
        try:
            import onnx_asr
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = 4
            options.inter_op_num_threads = 1
            # A local path without a Hub model ID keeps recognition offline.
            self._model = onnx_asr.load_model(
                model="nemo-conformer-tdt",
                path=model_directory,
                quantization="int8",
                providers=["CPUExecutionProvider"],
                sess_options=options,
            )
        except Exception as error:
            raise AsrError(f"Unable to load local Parakeet model: {error}") from error

    def __call__(self, payload: bytes) -> str:
        samples = asr_samples(payload)
        try:
            return self._model.recognize(samples, sample_rate=ASR_SAMPLE_RATE).strip()
        except Exception as error:
            raise AsrError(
                f"Parakeet could not transcribe this recording: {error}"
            ) from error
