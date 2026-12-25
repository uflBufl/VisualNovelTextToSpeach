# TODO

## Dependency audit

- [ ] Upgrade Pillow when a release fixes [ImageMath](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
  Update the app, both Chatterbox locks and MOSS SoundEffect. Remove the
  corresponding audit exceptions, run `python scripts/dependency_audit.py`
  and verify the affected speech runtimes.
- [ ] Move Qwen TTS off its upstream Transformers 4.57.3 pin once a compatible
  release includes the [serve fix](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6).
  Remove the serve exception, verify Qwen on Windows CUDA and rerun
  `python scripts/dependency_audit.py`.

## Reading

- [ ] Replay unspaced `I...`, `l...` and `|...` on game frames. PP-OCR can
  return `l...` for all three in Helvetica. Test recovery using a confirmed
  story position and speaker, preserving literal readings when ambiguous.
- [ ] In a live map event with a choice or unsigned narration, verify the
  player controls choices, only the narrator reads unsigned lines and ordinary
  dialogue resumes on leaving the map.
- [ ] On a saved anecdote route eligible for flowerpot achievement banner
  `302006092`, verify a single advance and an open ending screen.

## Windows verification

### GitHub Actions

- [ ] Verify the portable build and its extracted ZIP on a fresh Windows
  runner. Check offline dialogue and caption OCR separately from clean-cache
  Pocket synthesis, Rust audio startup with bundled PortAudio, native capture,
  the game decoder and the Windows crash extension.
- [ ] Verify Windows process rollback and shutdown, native recording failures,
  voice cache cleanup, file handling, audio hard links, diagnostics and the
  isolated speech environments. Inspect failures and rerun affected checks.

### Live session with the game

Use Windows 10 build 19041 or newer with Media Foundation and a visible game
window. In **Support and logs**, use **Start session** and **Export selected**.
Only enable **Record game video and audio** when sharing game content is OK.
The technical report alone cannot verify the sound or video.

- [ ] **Reading**. Check readiness and start a spoken scene. Switch away
  at the end of a short line, return, stop and restart. Check for stale or
  overlapping speech. Pause during an in-game voice, resume and restart
  on a completed line. Check that the text and wait state advance correctly.
- [ ] **Recording**. Play a distinct sound in an unrelated app. Stop the
  session manually. Check the exported MP4 and CAF tracks for isolation,
  first and last samples, newly started and retired speech workers, clock
  alignment and reported frame drops.
- [ ] In separate short recordings, let the timer expire, change the output
  device if another is available, and close a disposable captured window.
  Check each stop reason and partial track recovery. On a test system
  without optional Media Foundation, verify OCR still works.
- [ ] **Fish S2 Pro GGUF on NVIDIA**. From a relocated ZIP with the managed
  runtime, stop a cloned Voices preview during playback. Use the same
  settings for a Stories preview and uncached generation. Cancel during
  inference, resume and let it finish. Compare server launches, requests
  and confirmed exits in `performance.json`. Check memory under game load
  before enabling parallel generation.

### Separate hardware and model checks

- [ ] In a fresh profile verify automatic OpenMOSS GGUF selection. Interrupt
  setup, retry, restart and render without manually choosing Python or CUDA
  wheels. Compare registered and legacy inline voices and reuse of unchanged
  references. Measure loaded RAM and VRAM on CPU and Vulkan before adding
  estimates to Models.
- [ ] On CUDA with an existing Coqui 0.28 or earlier voice, use Coqui 0.29
  and pinned XTTS v2 weights. Restart and speak a different line from the
  same voice. A fresh clone in [the smoke test](scripts/check_windows.py)
  cannot verify migration.
- [ ] On BF16-capable CUDA with space for the 8B weights, exercise the
  [MOSS Delay stack](backends/moss-tts-delay/pyproject.toml) with shared
  FFmpeg. Verify trusted processor and model loading, revision, dtype,
  attention, GenerationMixin and custom generation lookup, finite output
  with a checksum-bound reference, and clean shutdown.
- [ ] Verify the [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)
  Windows build and local cloning before enabling it there.
- [ ] Benchmark cold local and network reads and copies separately from
  warm-cache measurements on systems with those storage configurations.

## macOS speech setup and capture

- [ ] On a clean Apple Silicon install check automatic MOSS Local MLX
  selection, missing runtime setup, interrupted download, retry, restart
  and a real render before promoting the stack.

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

## Investigate on recurrence

- [ ] On macOS anecdote `click-point-off-display`, confirm one retry on a
  fresh frame resumes reading without manual advancement.
- [ ] For a ScreenCaptureKit application connection interruption, retain the
  NSError domain and code. Verify one retry with a fresh epoch under the
  original request deadline. Investigate `-3805` lifetime interference only
  if it recurs with serialized ownership.

## Qt lifetime and shutdown

- [ ] Trace the active worker if teardown times out after
  `test_live_scope_failure_explains_story_match_instead_of_missing_text`.
  Capture the blocked worker stack during the timeout and verify the next
  test starts with an empty pool.
- [ ] On a macOS SIGSEGV, keep the full test order, failure bundle,
  faulthandler output and native report. On the failing revision run
  `uv run python -m scripts.reduce_unittest_crash <bundle>`. Match the native
  stack, isolate the preceding owner and add a deterministic lifetime test
  before changing cleanup. A passing retry leaves the corresponding case open.

  | Failure site | Evidence to isolate |
  | --- | --- |
  | [Restoring Stories stages](tests/pregeneration/ui/test_dialog.py) | Match `Sbk_QObject_Init` during `_IconPaletteFilter` construction for Continue. Isolate the preceding owner before changing button or filter ownership. |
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
