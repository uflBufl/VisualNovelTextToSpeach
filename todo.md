# TODO

## Dependency audit

- [ ] Upgrade Pillow when a release fixes [ImageMath](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
  Update the app, both Chatterbox locks and MOSS SoundEffect. Remove the
  corresponding audit exceptions, run `python scripts/dependency_audit.py`
  and verify the affected speech runtimes.
- [ ] Move Qwen TTS off its upstream Transformers 4.57.3 pin once a compatible
  release includes the [serve fix](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6).
  Remove the serve exception, verify the Qwen runtime and rerun
  `python scripts/dependency_audit.py`.

## Reading

- [ ] Once the player has unlocked Corner of the Otherworld on macOS, replay
  an open Ashmere Reading Club conversation under Ties of the Story. In The
  Faerie Trove II (`4062008`, turns 1-3), verify Bozzetto, one narrator turn
  and Coppélia. Alternatively, check Bozzetto, the narrator and Angelica in
  The Faerie Trove I (`4062002`, turns 4-6). Leave choices to the player.
- [ ] Check the flowerpot banner in Bkornblume 6, Nebelmonat, on a save with
  `Water` in chapter 2 and `Dry the flowers` in chapter 4. Start Reading before
  `302006077`. When the player selects `Leave it be`, verify one silent advance
  from `302006092` and playback of `302006085` with the ending left open.
- [ ] Automate WGC regression tests with a synthetic window. Compare static
  and changing frames at 0 and 250 ms intervals and verify recovery after
  resize and simulated scale changes. Use saved recordings to check frame
  pacing, dropped frames and audio sync.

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

- [ ] Compare
  [Sopro V2 Turbo](https://huggingface.co/samuel-vitorino/sopro-v2-turbo) and
  [MOSS-TTS-Nano ONNX](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX)
  for CPU use. Check pronunciation of game names, numbers
  and abbreviations. Revisit [Chatterbox Flash](https://huggingface.co/ResembleAI/chatterbox-flash)
  only if ZONOS leaves a gap for streaming English clones.
