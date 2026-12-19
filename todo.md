# TODO

## Universal visual novel reading

- [ ] Resolve each capture target, dialogue crop, speaker/text split and optional scene from one calibration snapshot. Use it for live and manual reads, diagnostics, previews and replay. Verify target changes, profile overrides, pixel edits and disabled scenes.
- [ ] Isolate Reverse: 1999 extraction, voice references, layout rules and navigation behind game-specific providers. Verify basic CLI and desktop reading without the extractor and preserve explicit source authority and window checks for Reverse.
- [ ] Give dialogue, captions and game-specific readers a shared observation contract. Keep layout rules out of speech scheduling and verify transitions, duplicate suppression and manual navigation.
- [ ] Move recognition, content matching, audio routing and navigation state out of the controller into their respective owners. Verify cancellation, late results, pause, stop and replay for each move.
- [ ] Give saved voice choices and capture settings a single recoverable commit per user action. Verify restart at interrupted writes and preserve headless decisions, existing SQLite state and portable packs.
- [ ] Separate playback contracts from Stories generation and specialist authoring. Load preparation UI on demand. Check import boundaries, live fallback, published audio and packaged entry points.

## Map notes and conversations

- [ ] In a live event with a choice or unsigned narration, verify that the player keeps control, only the narrator reads the unsigned lines, and ordinary dialogue resumes after leaving the map.

## Anecdote playback

- [ ] On the next live macOS `click-point-off-display` failure, confirm that the reader retries once on a fresh frame and resumes without manual advancement.
- [ ] Check the conditional flowerpot achievement banner 302006092 with an eligible saved route. Confirm that it advances once and that the ending stays open.

## Windows native crash diagnostics

- [ ] Verify the Windows portable bundle self-test imports `vntts._windows_crash`. On the next real SIGABRT, check that `fatal-crashes.json` contains the UTC time, native caller offsets and Python frames in the same entry.

## Stories generation performance

- [ ] On Windows, profile repeated SQLite opens during selected generation. Only retain a connection if an in-place restore can be detected even when file size, mtime and the SQLite header are unchanged. Verify with a replaced cancellation record.
- [ ] At the next shared queue library update, expose a byte or stream loader using its existing parser. Replace the temporary file in `load_generation_queue_snapshot` and verify equivalent queue identity and malformed-input errors.
- [ ] Reuse the verified voice manifest, typed catalog and reference hashes across `_validate_voice_input`, `_validate_rebase_voice_authority` and `_inspection_voice_routing` during one workbench refresh. Check plain and rebased stories, a file swap before display and independent checks at publication and generation.
- [ ] Reuse the checked manifest and reference hashes in `reviewed_waveform_publication`, `reviewed_rejection_fallback` and `known_role_reuse`. Preserve the legacy narrator rules, strict queue ID overrides and independent publication checks. Compare ledger identities and test changed inputs.
- [ ] For local model directories, measure duplicate reads in `sha256_control_path` and `_control_directory_files` within one snapshot. Derive the tree digest from a single inventory where safe. Preserve the check across engine startup and verify changes during enumeration, empty trees, Unicode and file replacement.

## Live Reading OCR

- [ ] Distinguish an initial `I` from a literal `|` during English OCR. Verify both versions of “I remember this station from the summer we met.” in white 30 px Helvetica and Arial on a dark background at 2x scale. Require both characters to reach speech intact in automatic and explicit dialogue areas. A text-only replacement would corrupt genuine pipes.
- [ ] On Windows, run the packaged `--package-self-test ocr` with a fresh profile, no network and no installed speech models. Verify both dialogue and caption text.

## Game and live speech setup

- [ ] On Windows x64 with NVIDIA, test Fish S2 Pro in a relocated portable build and with managed setup. With CUDA Toolkit 13.1 installed, verify the MLX gather probe and a cloned preview using the bundled CUDA 12.9 headers. Check streaming and cancellation, and Stories with scene instructions. Measure VRAM before enabling parallel Fish synthesis on Windows.
- [ ] On Windows, verify that Stories, Voices and generation retain the same Fish worker PID across an interrupted preview with unchanged settings and release it after cancellation or completion. Check `generation-stalls.json` for device pressure during any stall.
- [ ] Measure loaded RAM and VRAM for the Windows MOSS Local GGUF model with CPU and Vulkan placement before adding a memory estimate to its Models row.
- [ ] Qualify the [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) Windows build and local cloning before enabling it there.
- [ ] Compare [Sopro V2 Turbo](https://huggingface.co/samuel-vitorino/sopro-v2-turbo) and [MOSS-TTS-Nano ONNX](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX) as CPU candidates after the ZONOS check. Verify Windows setup and use game lines with names, numbers, and abbreviations to check pronunciation. Revisit [Chatterbox Flash](https://huggingface.co/ResembleAI/chatterbox-flash) if ZONOS leaves a gap for streaming English clones.

## Active - Support 31 Reading and recorder defects

Evidence: `vntts-support (31).zip` and diagnostic session
`1b42f6a6721a4848a9ee845c37837fd5.zip`, build `579f9a70`, 2026-11-17.

- [ ] Complete Windows process-loopback adverse-path qualification: run native
      clock and activation-blob lifetime tests, then check acquisition/writer
      failure and teardown; a rejected clock must retain previous/current packet
      values. Keep diagnostic source-correlation qualification separate above.
- [ ] Complete Windows video adverse-path qualification: check journal failure
      and failed finalization, retaining the original error and bounded teardown.
      Run native Windows recording regressions; ordinary readiness and normal
      stop no longer need to be repeated as unverified prerequisites.

## Native capture - remaining macOS qualification

- [ ] On suitable macOS hardware, check monitor/Retina changes, mixed DPI,
      multiple monitors, SDR/HDR, other fullscreen implementations, and explicit
      display capture independently. Unsupported configurations must fail
      explicitly without a desktop fallback.
- [ ] If the ScreenCaptureKit application-connection interruption recurs, retain
      its NSError domain/code and verify the one-retry recovery against the same
      request deadline and fresh epoch. The original interruption is not yet
      reproduced reliably; automated recovery tests do not establish its cause.

## Active - Finish diagnostic-session native acceptance

- [ ] **D1 - Qualify remaining recorder adverse paths.**
      During a relevant native game run, change the actual default output device.
      For unexpected source exit, verify independent game/video and journals
      survive, then record the replacement worker under a new identity until the
      original deadline. Keep Windows native lifecycle acceptance on its own host.
      Qualify only captured intervals, including readiness/startup and final
      cutoffs; no physical-speaker claim.

## Rust audio native acceptance gaps

- [ ] Complete adverse-path qualification of `scripts/mac_live_recording/process_tap.m`:
      native permission denial, worker exit/restart, device change and reverse
      teardown. The positive-path native gate now has exact-source PCM correlation
      and full 300s/180s exact-window recordings; do not repeat it as an untested
      prerequisite. Keep explicit PID/path/start time/HAL ownership and no parent,
      desktop or global-audio fallback. Investigate ScreenCaptureKit -3805 lifetime
      interference only if serialized ownership reproduces it.

## Remaining Reading and deferred layout work

- [ ] **Deferred document and new-game reading layouts.**
      Architecture: [text-reading-architecture.md](docs/text-reading-architecture.md).
      Plan these features separately when requested:
      - validate new-game discovery without catalog/resources, different text
        styling and short captions;
      - plan the shared layout-format migration for dialog_region/OCRRegions,
        story_region and future document areas before adding more readers;
        migrate persisted calibration/profile/preview/replay consumers together,
        retaining current ordinary calibration until that migration is complete;
      - extend the replacement-reading owner with per-document position, then
        implement the document reader, ordering and source-free overlap;
      - verify optional source/prepared-audio integration and strict sequence
        behavior across all implemented layouts;
      - verify new-game reading after those feature changes.
      The generic path must read valid OCR with a standard available TTS voice;
      no resource parser, story index or game-specific reference is required.
      Never inherit a previous game's source binding for a newly selected game.
      Register new readers through the common observation contract; do not add
      game/mode branches throughout controller, audio routing or navigation.
      Use the captured Easter backward-scroll pair to verify unchanged paragraph
      identity and clipped-prefix handling; capture new-text/page-turn sequences,
      clipped paragraph starts and full viewport jumps before accepting the flow.
      Verify source order, no rereading and preservation of queued speech.
      Use `.codex/investigations/text-location-20261110/` for the actual page and
      `.codex/investigations/text-location-20261109/` for normal/quote controls.
      Compare configured alternative reading areas with fallback-only text
      detection/line recognition, preserving the current normal-dialogue path.
      Reuse the offline detector
      evidence in `.codex/investigations/text-location-20261109/`.
      Preserve configured reading bounds. Generic screen reading may use optional
      source enrichment but must not require a catalog match. Explicit
      source-bound/sequence routes retain strict source authority.
      Book reading must preserve paragraph boundaries and already-read position;
      define page-advance behavior separately from per-dialogue auto-advance.
      Add explicit page presence/text-only semantics instead of the ordinary
      bright-dialogue gate; order detected lines geometrically before grouping.
      Preserve the location Narrator record: scrolling
      reveals it inside the right page as well as the left metadata. Exclude
      duplicate side-panel text by content bounds, not by deleting source rows.
      A backward viewport update must not reanchor automatic reading to an older
      source occurrence; keep ordinary dialogue navigation behavior unchanged.
      Agree further feature slices separately.

- [ ] **REC-02-01 - Native Windows recorder qualification.**
      On Windows10 2004/build19041+, record distinct selected-game and unrelated
      audio signals and prove only the selected process tree is present. Check
      speech-worker arming before PCM, late/retired workers, Stop/deadline,
      source/parent exit, device changes, partial CAF recovery, MP4 decode and
      truthful dropped-video metadata. Ordinary OCR capture must remain usable
      when optional Media Foundation components are absent. Native runtime and
      privacy acceptance are separate from the passing portable unit tests.

- [ ] **Audio query recovery (AUDIO-29-01):** if a native query fails again,
      retain its query/worker IDs and last parent/native phase to diagnose
      the failure before changing worker ownership or retry behavior.

## Repair current GitHub CI failures

- [ ] Qualify native UI test ownership so discarded tray widgets are destroyed on the GUI thread; obtain a reproducible owner/lifetime sequence before changing it. If native app exit0 after initial UI readiness recurs unexpectedly, capture the quit reason and in-flight task/drain order; manual closure versus unexpected exit remains unconfirmed. Keep that exit investigation separate from the reproduced retired-signal completion and from Rust feeding.

## Continue regular-file admission through remaining integrity owners

- [ ] On Windows, qualify candidate-directory replacement/alias refusal before cleanup, active claims and normal retry with native directory identities/locking/rmtree. Mac proofs do not establish Windows behavior.

- [ ] Qualify admitted SHA readers and direct/recursive/runtime copy behavior on Windows, including native metadata/alternate streams, DLL/junction handling and executable behavior. Local Mac output identities, metadata, relocated interpreter provenance and warm-cache throughput passed; cold-disk/network throughput and native model generation remain unmeasured.

- [ ] On Windows, validate admitted bounded WAV/PCM decoding, PNG/JPEG/TIFF screenshot decoding and RGB/crop after source closure, cancellable MOSS model hashing, optional reference duration and native log diagnostics. Exercise registered and legacy inline MOSS references, unchanged-reference cache reuse, cancellation/retry and decoder/source cleanup using real files; Mac descriptor and loopback tests do not certify Windows virtual I/O or actual model generation.

- [ ] On Windows, qualify complete and streaming admitted text reads: UTF-8/BOM/ASCII/default locale, regular aliases, source closure and JSONL first-line/iteration behavior. Verify the dependency-audit script starts before project installation. Mac FIFO/descriptor proof does not qualify Windows filesystem behavior or non-UTF-8 locale execution.

- [ ] On Windows, qualify admitted ZIP intake for MOSS runtime and managed game decoder, plus native-probe archive member sources. Verify valid/invalid archives, source closure, member bytes/metadata, refusal before publication and retry. Mac FIFO/byte-parity tests do not establish Windows filesystem or DLL behavior.

## Qualify remaining model dependency risks

- [ ] On CUDA, load the pinned XTTS v2 weights with Coqui 0.28 and generate
      speech with a pre-upgrade saved voice. Restart the process and verify
      that it uses the same voice file to speak a new line on the GPU.
- [ ] Qualify the fixed candidate against MOSS Delay's trusted remote processor
      and model loading, including AutoModel's injected GenerationMixin and
      automatic custom-generation lookup. The captured default model snapshot
      has no custom_generate files; mutable/default or custom repositories are
      not a permanent reachability exemption. Preserve revision forwarding,
      CUDA/BF16 refusal, dtype/attention options and actual generated audio.

## P0 - Stabilize Windows audio and the OpenMOSS runtime

- [ ] **Validate on Windows:** the captured `wdmaud.drv`/PortAudio teardown race
      now has owner-thread-only stream teardown, cancellable 50 ms PCM writes and a
      bounded reader quiescence barrier covering capture, OCR, synthesis and
      playback before restart or shutdown. Stress focus loss plus stop/restart at
      short-stream completion. Gate: no native crash, stale audio or overlapping
      output stream; the support archive records matching stream owner and lifecycle
      events.

- [ ] On the next Windows preview underflow in Voices or Stories, compare the failed attempt’s native callback and output timing with a successful attempt on the same device using a fresh support archive.

## P1 - Qualify remaining Python and speech runtimes

- [ ] **Validate on a Windows CUDA host:** qualify the Python 3.14 MOSS Delay
      candidate with its atomic Torch/TorchAudio/TorchCodec stack and a supported
      shared FFmpeg build. Require CUDA import, one checksum-bound reference-conditioned render,
      finite audio and clean shutdown. CPU-only hosts
      must return a clear unsupported-backend result instead of loading the 8B
      model.
- [ ] **Ready after the production MOSS qualification:** make runtime preparation
      select only a qualified stack from detected hardware. Exercise absent runtime,
      interrupted download, retry and restart on clean macOS and Windows. Users
      must not choose Python or CUDA wheels manually.

## P2 - Optional model experiments

- [ ] **Optional validation:** on a CUDA host, compare MOSS Delay 8B with MOSS Local
      4B on the existing checksum-bound 46-line corpus. Preserve group identities,
      WAV hashes, quality signals and model provenance; do not repeat the
      completed Local-4B/XTTS comparison.
- [ ] **Optional validation:** evaluate typed non-verbal events with official MOSS
      SoundEffect v2 on a CUDA BF16 host using the locked runtime, the pinned
      checkpoint, a small fixed corpus and multiple checksum-bound seeds.
      Require technical and blinded perceptual approval before adding a provider;
      unsupported effects remain explicit omissions.

## Investigate intermittent macOS Qt test crash

For a new Darwin SIGSEGV, keep the full failure bundle and native report. On the failing revision run `uv run python -m scripts.reduce_unittest_crash <bundle>` to narrow the order. Reproduce the same native stack and establish a deterministic lifetime regression before changing runtime ownership.

- [ ] If the Stories menu SIGSEGV recurs with Qt-created actions, capture the order, native stack and wrapper type at the first failure. Bisect the audition retry, failed automatic update and index choice during discovery with worker-thread GC after each test. Distinguish the failing call from the former `Sbk_QAction_Init` stack before changing lifetime handling.

- [ ] Isolate the intermittent macOS qt-app SIGSEGV at `test_backend_setting_reloads_speech_without_app_restart` while `player_session._replace_runtime` runs in a pooled thread. The historical five-test prefix and full4488 run passed, but their private logs are not a reproducible input. Record the full current discovery order and native stack on the next failure, then narrow that failing prefix. Establish a repeatable owner/lifetime sequence and deterministic regression before changing runtime ownership; passing reruns do not establish a cause or repair.

- [ ] Reproduce/bisect the October 8 remainder SIGSEGV at `tests.test_history.DialogueHistoryDialogTest.test_slow_replay_keeps_qt_responsive_and_reports_completion` under a freshly recorded full-discovery order. The October 9 portrait selector (196modules) and an earlier3565-selected-test run reproduced the same slow-history-replay SIGSEGV, while identical selections also passed. Historical prefixes were not checked in: record the full current order and faulthandler/native output on recurrence, then bisect that captured prefix; causality is not established. Gate: narrowed repeatable Qt/pooled-thread owner sequence and a deterministic lifetime regression; a successful retry does not resolve it. The October 9 task/command full-run remainder twice crashed at tests.test_replay_shutdown.ReplayShutdownTest.test_failed_stop_retains_real_snapshots_until_workers_finish in Shiboken mainThreadDeletionHandler after all five Qt shards passed; record a fresh failing process order/native stack before selecting a repair. Unchanged main passed full3853; isolated replay, readiness/replay and preceding Qt prefixes passed. Readiness fixture ownership is now separately qualified on successful and failing assertions, and final local/fresh-main branch full3863 pass, but SIGSEGV causality remains unestablished. Narrow the owner sequence if it recurs; passing retries do not close this gate.

- [ ] Reproduce/bisect the October 7 qt-assets SIGSEGV at `test_model_verification_can_finish_after_close_without_updating_ui`: native stack enters QObjectWrapper disconnectNotify during QDialog child destruction. Compare the exact 21-test shard on main and the cancellation branch; four fresh main processes passed, so causality is not established. Record a fresh native stack and exact process test order on recurrence; gate: a narrowed repeatable teardown sequence and an explicit owner-lifetime check, without treating a successful retry as a native crash fix.

- [ ] Compare the October 6 qt-app-2 native GC SIGSEGV in `test_settings_and_assets_apply_without_blocking_qt_events` with the existing owner-deletion investigation. Stack enters QAction disconnectNotify/QMenu destruction while player-session configuration runs. The exact original 43-test prefix passed in three fresh processes and under GC thresholds (50, 5, 5); the confirmed menu/action native ownership repair passes its separate lifetime regression, but is not a proven crash fix. Next gate: reproduce/bisect the preceding-owner sequence with faulthandler before further lifecycle changes.

- [ ] A macOS changed-test run intermittently terminated with `shiboken6` `mainThreadDeletionHandler` SIGSEGV during pure-Python `test_player_session` after UI tests. The exact final 10-test sequence passed 10 times, the full onboarding/person/player sequence passed five times, and a later 2734-test selector passed. Reproduce and bisect an earlier Qt owner in the remainder shard with faulthandler before changing cleanup; record the full failing order and native stack if it recurs, then add the minimized reproduction to tracked tests. Gate: a narrowed failing sequence and a deterministic cleanup check.

## Active - Continue cleanup ownership expansion

- [ ] **Windows job acquisition next gate:** qualify actual native failures before assignment, before resume and after resume on Windows. Current `__init__` closes job through raw cleanup and allocates `_ExtendedLimits` after handle acquisition outside its guard; assign/resume finally blocks can replace primary errors. Stage the existing cleanup leaf only after native ownership checks; prepare limits before acquisition. Four CloseHandle results are ignored and close clears `_handle` on FALSE. Microsoft documents FALSE as failure, but it can mean INVALID_HANDLE rather than a leaked valid handle; preserve returned status/last error and prove valid-handle cleanup and no runnable child with real Windows failure injection. Keep the two-second process wait budget; successful host-crash test and mock cleanup order do not qualify these failures.

## Remaining - Shared audio storage

- [ ] Qualify shared WAV hard links on the supported Windows filesystem.
      Keep explicit same-filesystem/link errors and existing audio intact; do
      not add a silent copy fallback.
