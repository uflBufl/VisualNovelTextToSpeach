# Speech engines and voices

Open **Settings > Models** to compare speech models, download one or remove
its files. Installed models appear under **Speech** for live reading
and under **Generate with** in **Stories** for preparing audio ahead of time.
Restart when Settings requests it after a change to the live model or runtime.
The current engine controls new speech. Prepared recordings keep their own
model and voice.

## Pocket TTS

Pocket TTS is the default live engine. Its built-in voices work without an
account. The portable packaging scripts stage its Python runtime, and a source
checkout can prepare the locked CPU environment with uv when needed.

To use your own recordings, select **Include cloning** before downloading
Pocket TTS, or **Add voice cloning…** in the same row if Pocket is already installed.
Complete Hugging Face sign-in and accept the original model
terms in your browser, then continue the download in VNTTS. Setup supports
progress, cancellation and retry and reuses cached files. After preparation
the local model can load without signing in again.

## MOSS-TTS Local v1.5

- **Apple Silicon macOS** uses the isolated MLX engine. Download MOSS in
  **Settings > Models** to prepare the runtime, model and tokenizer.
  The default model files total about 7.3 GB. Select a narrator voice
  reference under **Voices > Edit voices...**. Use `VNTTS_MOSS_MODEL` for a
  compatible custom MLX model.
- **Windows x64** uses the OpenMOSS native runtime. Download MOSS in
  **Settings > Models**, then select MOSS-TTS and a narrator reference under
  **Voices > Edit voices...**.
  Keep about 9.1 GB for the two Q8 model files plus installation
  headroom. The Microsoft Visual C++ x64 runtime must be installed. VNTTS checks
  the native executable, verifies downloads and reuses them on later launches.
  The default requests Vulkan offload for the backbone and keeps the auxiliary
  model on the CPU. Check the reported placement after the model loads.

For manual Windows setup, extract the matching
[OpenMOSS release](https://github.com/AlexRedby/openmoss/releases/tag/v0.3.0-vntts-timing-2)
with its DLLs and put both
[Local v1.5 Q8 model files](https://huggingface.co/ilintar/moss-tts-local-gguf/tree/main)
in one folder. Run from the repository root with your actual paths:

```powershell
.\scripts\run-moss-windows.ps1 -Server C:\MOSS\moss-tts-server.exe -Model C:\MOSS\moss-tts-local-1.5-q8_0.gguf
```

The script applies overrides for that launch. Use `-GpuLayers 0` for CPU or
reduce the layer count to leave VRAM for the game. `-CodecOnGpu` moves the
entire auxiliary model to the GPU. The combined weights alone exceed 8 GB
before working memory. Use `-Application` to launch an existing portable
executable or `-NarratorReference` to benchmark generation.

## Other engines

- **Chatterbox Nano** uses Metal through Chatterbox MLX on Apple Silicon,
  in a separate Python 3.12 runtime. **Settings > Models** prepares the runtime
  and reuses complete pinned weights from existing Hugging Face caches.
  Apple Silicon packages include this runtime. To prepare it in a source checkout,
  use `uv sync --project backends/chatterbox-nano-mlx --locked --python 3.12`.
  Other platforms keep the PyTorch runtime in `backends/chatterbox-nano`.
- **Qwen3-TTS** reads English in VNTTS and requires a voice recording. It uses
  CUDA on supported NVIDIA GPUs on Windows, or MLX on Apple Silicon.
- **Coqui XTTS v2** requires acceptance of the model terms. The `stable`,
  `natural` and `expressive` profiles control generation. For terminal
  configuration, see [CLI and diagnostics](diagnostics.md#terminal-reading).
- **MOSS Delay** is an offline comparison backend. See
  [Offline model comparison](offline-model-comparison.md) for its test harness.

The [source build](development.md#source-build) updates existing
`backends/*/.venv` directories for the current platform. If the app manages
an installed engine in local app data, it verifies a replacement before
switching when dependencies change. Update linked environments and those
selected by [environment variables](../vntts/speech/runtime/platform.py) separately.

A packaged app with a missing bundled runtime requires a complete compatible
bundle.

## Assign a live voice

Open **Voices > Edit voices...** to audition voices on the same text and assign
one to Narrator or a character. You can enter a character name as it appears in OCR
even when it is absent from an imported manifest. The selected live fallback
voice does not change already prepared recordings. See
[Choose where speech comes from](playing.md#choose-where-speech-comes-from).

To use a local recording, open **Voices > Voice libraries...**, choose **Add
voice from audio...**, and save the library selection. Then choose the imported
voice for Narrator under **Voices > Edit voices...**.

Use short, clean, single-speaker references without overlapping speech or
music. Available engines can differ in how they choose and condition on
references. For objective checks and the limits of automated signals, see
[Voice quality gates](voice-quality-gates.md) and the
[reference preflight](diagnostics.md#reference-and-render-checks).
