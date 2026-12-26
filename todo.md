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

- [ ] When an already unlocked map replay on macOS includes unvoiced text
  between named speakers, verify the narrator reads it once and the next
  speaker resumes. Use only previously opened scenes and leave choices to the player.
- [ ] On a saved anecdote route eligible for flowerpot achievement banner
  `302006092`, verify a single advance and an open ending screen.

## Windows verification

Use PowerShell at the root of a current `main` checkout. Close VNTTS first.
No portable archive, game or administrator session is needed. Skip a section
when its prerequisites are missing and leave its boxes open. For an OCR-only
host without Media Foundation use the [smaller build](#specific-test-environments)
in place of `scripts/build.py`.

```powershell
git pull --ff-only
git rev-parse --short HEAD
uv run --no-project python scripts/build.py
```

Continue after a successful [source build](docs/development.md#source-build).
Keep the revision and the results below. Each `Results folder` is separate.
Copy its `summary.json` before cleaning temporary files. On failure keep the
whole folder locally, including logs, until the cause is known.

### Desktop with sound

- [ ] **Playback recovery.** On an unlocked desktop with an active output
  device and 2 GiB free in TEMP, run the command below. Let the test window
  close itself. Expect the bundled speech sample to break off and restart
  from the beginning. Check `speech_recovery: passed` and the measured
  `dispatch_to_onset_ms` in the summary.
- [ ] **Window closure, same run.** Check `window_recovery: passed` and
  `window_stop: target_closed`. The probe keeps the window process alive,
  decodes the MP4 through the last recorded timestamp and checks both
  independent audio tracks after closure. The deliberately interrupted
  source can mark the underlying session incomplete. Use the probe summary.

```powershell
uv run --no-sync python -m scripts.windows_recovery_check
```

### Storage

Choose two different, similarly sized regular files per volume. Keep room
for two temporary copies of the second file on a local disk. For a cold
client run, restart Windows after the build and use files untouched since
restart. Enter paths without quotes. Keep both JSON outputs with the storage
type and cache conditions. Each run times a SHA-256 read and a separate
copy to local TEMP, then repeats each operation. Mark uncertain cache state
as first access only. Server cache state is independent of a client restart.

- [ ] **Local disk.** Compare first and repeat timings for each operation.
- [ ] **Network share, if available.** Repeat on one share. Record whether
  the server cache was cold or unknown. Keep unverified cold runs open.

```powershell
uv run --no-sync python -m scripts.windows_storage_check --storage local --read (Read-Host 'Local file A') --copy (Read-Host 'Local file B')
```

```powershell
uv run --no-sync python -m scripts.windows_storage_check --storage network --read (Read-Host 'Network file A') --copy (Read-Host 'Network file B')
```

### OpenMOSS Local on Windows x64

- [ ] **First install, fresh Windows profile only.** Leave existing profiles
  intact. With VC++ x64 and space for 9.1 GB of weights plus headroom, run
  `uv run --no-sync vntts-app`. In **Setup > Settings... > Models**, choose
  **MOSS-TTS Local v1.5 > Download**. During GGUF download select **Cancel
  download**, then retry. Confirm automatic native setup without choosing
  Python or CUDA wheels. Select MOSS under **Speech**, quit and relaunch.
- [ ] **Voice reuse, also possible on an existing installation.** Select
  MOSS in **Settings... > Speech**. In
  **Setup > Voice libraries... > Add voice from audio...**, use
  `samples/speakers/01.wav` or an existing reference. Under **Setup > Choose
  narrator voice...** select that recording and preview two different new
  phrases without closing the editor. Save the **MOSS C++** placement and
  **Support > Support and logs > Export report**. Check `native-speech.json`
  for `registered` and reuse (`encoded` then `cached-codes` on a fresh
  reference within one server process). A restart can re-encode the voice.
- [ ] **Loaded memory.** With the same model and reference, fully quit
  between runs. In a separate PowerShell set `$env:VNTTS_MOSS_AUX_CPU='1'`
  and `$env:VNTTS_MOSS_GPU_LAYERS='0'` before launching the app for CPU.
  Repeat with `$env:VNTTS_MOSS_GPU_LAYERS='-1'` for automatic offload.
  After the same preview record actual placement, GPU model, working set
  and dedicated GPU memory for the same server PID in Task Manager > Details.
  Count Vulkan only with confirmed offload. Keep estimates out of Models
  until both modes are measured. Close the temporary shell afterwards.

```powershell
Get-Process -Name moss-tts-server | Select-Object Id, WorkingSet64
```

### Specific test environments

- [ ] **OCR without Media Foundation.** Only on an existing Windows system
  without the Media Feature Pack, with working window capture and Tesseract,
  run the commands below. Check `without_media_foundation: true`,
  `status: passed`, speaker `Marcus` and the live fixture dialogue.
  Leave daily Windows features installed. A system with media DLLs returns
  `skipped` and does not qualify.

```powershell
uv sync --frozen
powershell -NoProfile -File scripts/build-windows-capture.ps1
uv run --no-sync python -m scripts.windows_recovery_check --ocr-only
```

- [ ] **MOSS Delay 8B.** Only with BF16 CUDA, sufficient memory and storage
  for 8B weights, and shared FFmpeg DLLs, run the command below.
  It downloads the pinned model and uses the bundled voice. Keep the results
  folder with the reference and output hashes, CUDA report, logs and
  `moss.wav`. Check `moss-delay: passed` and listen to the result.

```powershell
uv run --locked python -m scripts.check_windows --suite moss --reference .\samples\speakers\01.wav
```

### Developer follow-up with matching assets

- [ ] Compare registered and legacy inline OpenMOSS voices only with a
  compatible legacy server and DLLs. Use [the timing probe](scripts/moss_native_pause_probe.py)
  with `--timing-sequence`, identical model, reference and device and
  separate output folders. Verify the actual protocol and warm reuse.
- [ ] On CUDA with an existing Coqui 0.28 or earlier named voice, test a
  copy of the old cache on Coqui 0.29 with pinned XTTS v2 weights. Confirm
  the old speaker ID survives restart and reads a different phrase without
  a reference WAV or recloning. [The smoke test](scripts/check_windows.py)
  creates a new voice and cannot qualify migration.
- [ ] Confirm the [Delay stack](backends/moss-tts-delay/pyproject.toml)
  loads the trusted processor and model at the pinned revision, with the
  expected dtype, attention, GenerationMixin and custom generation lookup.
  Verify finite output for the checksum-bound reference and clean worker
  shutdown before the [corpus comparison](#p2---optional-model-experiments).
- [ ] Verify the [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)
  Windows build and local cloning before enabling it there.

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
