# TODO

## CI failures on main

See [CI run 51444186707](https://github.com/uflBufl/VisualNovelTextToSpeach/actions/runs/51444186707)
for `7b654017`. Reproduce the Windows jobs with
`uv run --frozen python scripts/run_ci_unittests.py --windows-part early`
or `--windows-part late`.

- [ ] Resolve the Pillow (`GHSA-rr9w-vmjp-9cg9`) and Transformers
  (`GHSA-p9cj-vqc4-6qf6`) findings across affected locks. Run
  `python scripts/dependency_audit.py` and verify the affected speech runtimes.
- [ ] Fix the Windows `early` job's `PermissionError` in
  `test_concurrent_implicit_pack_imports_keep_separate_destinations`.
  Check the first byte write in `vntts/advisory_lock.py` under concurrent
  acquisition. Both imports must produce distinct, valid voice packs.
- [ ] Fix the Windows `late` job's `ModuleNotFoundError` in
  `test_removal_preserves_s2_pro_and_shared_drama_weights`. Identify the
  missing import in `managed_snapshot_removal` in `vntts/model_catalog_assets.py`.
  Keep S2 Pro and shared Drama weights usable after removal.

## Reading

- [ ] Distinguish initial `I` and `|` in real English OCR. Render both versions
  of “I remember this station from the summer we met.” in white 30 px
  Helvetica and Arial on a dark background at 2x scale. Verify both characters
  reach speech unchanged with automatic and explicit dialogue areas.
- [ ] In a live map event with a choice or unsigned narration, verify the
  player controls choices, only the narrator reads unsigned lines and ordinary
  dialogue resumes on leaving the map.
- [ ] On a saved anecdote route eligible for flowerpot achievement banner
  `302006092`, verify a single advance and an open ending screen.

## Windows playback and portable build

- [ ] **P0.** Recheck the `wdmaud.drv` teardown crash with Rust audio output.
  Lose focus as a short line ends, then stop and restart Reading. Verify
  capture, OCR, synthesis and playback settle before restart or shutdown.
  Check for crashes, stale speech and overlapping streams. Match worker and
  stream ownership to lifecycle events in the support archive.
- [ ] Run [portable bundle verification](scripts/verify-windows-bundle.ps1)
  and confirm the frozen app imports `vntts._windows_crash`. Run the packaged
  `--package-self-test ocr` offline with a fresh profile and no installed
  speech models. Check both dialogue and captions.
- [ ] Exercise [Windows Job Object ownership](vntts/speech/backends/native_process.py)
  with real failures before assignment, before resume and after resume.
  Prepare `_ExtendedLimits` before acquisition. Cover initialization, assignment
  and resume with cleanup that preserves the primary error. Check `CloseHandle`
  results and last errors for job, process, thread and snapshot handles.
  Distinguish invalid handles from leaks before clearing ownership. Prove
  valid handles close and no runnable child survives within the two-second
  process wait budget.

## Speech setup and model checks

- [ ] On Windows x64 with NVIDIA, test Fish S2 Pro GGUF (`audio.cpp`) in a
  relocated portable build and managed setup. Check cloned preview, streaming
  and Stories generation. With unchanged settings, verify Voices, Stories
  and generation reuse the same server PID after stopping playback of an
  already rendered preview.
  Cancelling active inference must stop the server and allow a fresh retry.
  Check release when generation ends or is cancelled. Inspect device pressure
  in `generation-stalls.json` if progress stalls. Measure VRAM alongside a
  running game on smaller GPUs before enabling parallel synthesis by default.
- [ ] Measure loaded RAM and VRAM for Windows MOSS Local GGUF with CPU and
  Vulkan placement before adding a memory estimate to Models.
- [ ] **P1.** On clean macOS and Windows installs, check automatic speech
  runtime selection for the detected hardware, including MOSS Local MLX on
  Apple Silicon and OpenMOSS GGUF on Windows. Cover missing runtime,
  interrupted download, retry and restart without manual Python or CUDA
  wheel selection. Only promote a new stack after actual render validation.
- [ ] On CUDA, load pinned XTTS v2 weights with Coqui 0.28 and a voice saved
  before the upgrade. After restarting, speak a different line on the GPU
  from that same file. The fresh voice in [the smoke test](scripts/check_windows.py)
  does not cover migration.
- [ ] **P1.** On Windows CUDA, validate the [MOSS Delay stack](backends/moss-tts-delay/pyproject.toml)
  with Python 3.14, locked Torch, TorchAudio and TorchCodec, and shared FFmpeg.
  Check CUDA import, trusted processor and model loading, revision forwarding,
  dtype and attention options. Exercise AutoModel's injected `GenerationMixin`
  and automatic custom-generation lookup, including repositories with
  `custom_generate`. Verify finite audio from a checksum-bound reference and
  clean shutdown. Refuse unsupported CUDA/BF16 configurations before loading
  the 8B weights.
- [ ] Verify the [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)
  Windows build and local cloning before enabling it there.

## Native recording and capture

### Windows 10 build 19041 or newer (REC-02-01, Support 31)

- [ ] Record distinct game and unrelated audio and verify only the selected
  process tree is captured. Verify speech workers are armed before the first
  PCM samples. Exercise late and retired workers, source and parent exit,
  device changes, Stop and deadline expiry. Recover partial CAF files, decode
  the affected MP4 and check dropped-frame metadata. Keep OCR usable without
  optional Media Foundation components.
- [ ] Run [native clock and activation blob tests](scripts/build-windows-capture.ps1).
  Exercise process loopback acquisition and writer failures through teardown.
  A rejected clock must retain previous and current packet values.
- [ ] Exercise video journal and finalization failures. Preserve the original
  error, bound teardown and run the Windows recording regressions.

### macOS

- [ ] In a live diagnostic recording (D1), change the default output device
  and exercise unexpected source exit. Keep independent game and video tracks
  and journals intact. Record the replacement worker under a new identity
  until the original deadline. Check only captured intervals, including
  readiness, startup and final cutoffs. For the [process tap](scripts/mac_live_recording/process_tap.m),
  verify PID, executable path, start time, HAL ownership, permission denial
  and reverse teardown. Refuse parent, desktop and global audio fallbacks.
- [ ] Exercise monitor and Retina changes, mixed DPI, multiple displays,
  SDR/HDR, alternate fullscreen modes and independent explicit display capture.
  Unsupported configurations must fail explicitly without desktop fallback.

## Windows files and storage

- [ ] Check [voice candidate cleanup](vntts/voice_candidate_cache.py) with
  Windows directory identities, locks and `rmtree`. Refuse replaced directories
  and aliases, preserve active claims and verify normal retry.
- [ ] Verify SHA readers and direct, recursive and runtime copies with native
  metadata, alternate streams, DLLs, junctions and executables. Keep
  cold-disk and network results distinct from warm-cache measurements.
- [ ] Test complete and streaming text reads with UTF-8, BOM, ASCII and a
  non-UTF-8 default locale. Check file aliases, closure and both first-line
  and iterative JSONL reading. Check that the dependency audit starts on a
  clean Windows host before the project is installed.
- [ ] Check bounded WAV/PCM and PNG, JPEG and TIFF decoding, including RGB
  conversion and cropping after source closure. Exercise MOSS hashing
  cancellation, reference duration, registered and legacy inline voices,
  unchanged-reference cache reuse and real synthesis. Check native logs,
  decoder cleanup, source closure and retry after cancellation.
- [ ] Verify ZIP handling for MOSS runtime, managed game decoder and native
  probe members. Check bytes, metadata and source closure on valid inputs,
  rejection before publication on invalid inputs and successful retry.
- [ ] Verify shared WAV hard links on a supported Windows filesystem.
  Preserve existing audio and report cross-volume and link errors explicitly
  without a silent copy fallback.

## Investigate on recurrence

- [ ] On macOS anecdote `click-point-off-display`, confirm one retry on a
  fresh frame resumes reading without manual advancement.
- [ ] On a Windows SIGABRT, verify `fatal-crashes.json` stores UTC time,
  native caller offsets and Python frames in the same entry.
- [ ] For a Windows preview underflow in Voices or Stories, compare native
  callback and output timings with a successful attempt on the same device
  using a fresh support archive.
- [ ] For a failed native audio query (AUDIO-29-01), retain query and worker
  IDs and the last parent and native phases from `audio-lifecycle.json`
  before changing worker ownership or retries.
- [ ] For a ScreenCaptureKit application connection interruption, retain the
  NSError domain and code. Verify one retry with a fresh epoch under the
  original request deadline. Investigate `-3805` lifetime interference only
  if it recurs with serialized ownership.
- [ ] For an unexpected exit with status 0 after initial UI readiness, record
  the quit reason and task drain order. Distinguish manual closure from an
  application exit before attributing it to a worker.

## Qt lifetime and shutdown

- [ ] Trace the active worker if teardown times out after
  `test_live_scope_failure_explains_story_match_instead_of_missing_text`.
  Opening Stories from the prompt must leave no work running into the next test.
- [ ] Reproduce the tray widget disposal sequence and verify destruction
  on the GUI thread before changing ownership.
- [ ] On a macOS SIGSEGV, keep the full test order, failure bundle,
  faulthandler output and native report. On the failing revision run
  `uv run python -m scripts.reduce_unittest_crash <bundle>`. Match the native
  stack, isolate the preceding owner and add a deterministic lifetime test
  before changing cleanup. A passing retry leaves the corresponding case open.

  | Failure site | Evidence to isolate |
  | --- | --- |
  | `test_installed_stories_survive_unavailable_preparation_after_reopening` | `SignalManager::retrieveMetaObject` during `Sbk_QTimer_Init` in `GameSourceController`. Vary deferred deletion and GC between import, index selection and reopening. |
  | Stories menu | Record the Qt action wrapper type. Distinguish the former `Sbk_QAction_Init` stack. Bisect audition retry, failed automatic update and index choice with worker-thread GC. |
  | `test_backend_setting_reloads_speech_without_app_restart` | Pooled thread running `player_session._replace_runtime`. |
  | [History](tests/test_history.py) / `test_slow_replay_keeps_qt_responsive_and_reports_completion` | Slow playback and the preceding Qt and pooled-thread owners. |
  | [Replay shutdown](tests/test_replay_shutdown.py) / `test_failed_stop_retains_real_snapshots_until_workers_finish` | Shiboken `mainThreadDeletionHandler` while waiting for workers. |
  | Model verification after dialog close | `QObjectWrapper` disconnect during `QDialog` child destruction. Capture the current equivalent of the retired asset test. |
  | `test_settings_and_assets_apply_without_blocking_qt_events` | `QAction` disconnect and `QMenu` destruction during player configuration. |
  | `test_player_session` after UI tests | Shiboken `mainThreadDeletionHandler` during Python tests. Isolate the earlier Qt owner. |

## Deferred reading layouts

Plan these features separately when requested. Use the
[reading architecture](docs/text-reading-architecture.md) and shared observation
contract. Keep controller, routing and navigation independent of game and mode.

- [ ] Check new-game discovery before and after layout changes with varied
  styling and short captions. Generic reading must speak valid OCR with a
  standard voice without game resources or a catalog. Clear previous game
  bindings. Verify optional source and prepared audio across layouts while
  keeping explicit source and sequence routes strict.
- [ ] Before adding readers, plan a shared layout format for `dialog_region`,
  `OCRRegions`, `story_region` and document areas. Migrate saved calibration,
  profiles, previews and replay together. Keep ordinary calibration working
  through the migration. Compare configured alternatives with fallback-only
  detection and recognition within the selected bounds.
- [ ] Add per-document position, page presence, text-only detection, geometric
  ordering and paragraph overlap without a source. Define page advance
  separately from dialogue auto-advance. Preserve ordinary dialogue behavior.
  Exclude duplicate side-panel metadata by bounds while retaining the
  location Narrator row on the right page. Use the Easter backward-scroll
  pair or recapture it with ordinary dialogue and quote controls. Test page
  turns, new text, clipped starts and full viewport jumps. Preserve paragraph
  identity, source order and queued speech without rereading or moving back
  to an earlier occurrence.

## P2 - Optional model experiments

- [ ] After the ZONOS check, compare
  [Sopro V2 Turbo](https://huggingface.co/samuel-vitorino/sopro-v2-turbo) and
  [MOSS-TTS-Nano ONNX](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX)
  for CPU use. Verify Windows setup and pronunciation of game names, numbers
  and abbreviations. Revisit [Chatterbox Flash](https://huggingface.co/ResembleAI/chatterbox-flash)
  only if ZONOS leaves a gap for streaming English clones.
- [ ] On CUDA, compare MOSS Delay 8B with the existing MOSS Local 4B baseline
  on the [46-line corpus](docs/offline-model-comparison.md). Keep group IDs,
  WAV hashes, quality signals and model provenance.
- [ ] Evaluate typed non-verbal events with MOSS SoundEffect v2 on CUDA BF16
  using the locked runtime, pinned checkpoint, a small fixed corpus and
  multiple checksum-bound seeds. Require technical approval and a blind
  listening review before adding a provider. Keep unsupported omissions explicit.
