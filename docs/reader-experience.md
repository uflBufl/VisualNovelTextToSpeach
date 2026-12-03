# Reader experience

**Status: product design and acceptance criteria.** This describes the intended
reader journey, not a release checklist or a guarantee that every scenario has
passed native-platform acceptance. Use [Playing](playing.md) for operating
instructions and [Onboarding runtime](onboarding-runtime.md) for setup behavior.

Desktop reading design. A player opens a scene in a visual novel, turns on
narration, and returns to the game. Success is hearing the right line, keeping
control of the pace, and knowing how to stop. The window is a companion to the
game. It needs to occupy the player's attention only while they have a decision
to make.

## Everyday navigation

**Reading** opens on an ordinary launch. **Stories** opens the library for a
deliberate chapter choice, preparation or resuming a saved preparation job.
**Voices** opens the existing editor. Settings and support have one stable
secondary menu. Explicit entry points such as opening a prepared story or
editing a voice still open the requested destination. A running job can show
a quiet link back to its progress without taking over Reading.

## One Reading window

Start/Stop and Pause/Resume share a fixed row with the capture source picker.
Both buttons show icons and have accessible names. The picker offers the running
game windows and Screen region. Opening it refreshes the window list.

```text
Reading

                 Capture source
[Play] [Pause]   [ Reverse: 1999       v ]
Reading stopped

[Read once] [History] [Compact]
[ ] Auto advance after speech
```

Start changes to Cancel start or Stop in place. Pause stays visible while idle.
During playback a manual pause preserves the current position. If an output
change interrupts a line, Resume becomes available when an output is present
and restarts the interrupted line. Stop remains available while paused.
Selecting another source ends the old session and its queued speech before
binding the new target. Opening and dismissing the picker keeps reading.

Show the one-shot read action, History, Compact and the auto-advance setting
directly below the primary controls. Reflect the saved choice and key binding.
Changing a default for new installations is a separate product decision.
Show the speaker and selected line on Reading as soon as dialogue arrives.
Keep the line visible while paused or waiting, and clear it when the game changes.
The information button on a line shows its voice and audio source. If recognition
stays uncertain, show the observed text and a shortcut to check the dialogue area.
Voice editing, chapter preparation and technical diagnostics retain their own
entry points. The launch screen does not need copies of their controls.

## Set up only what the selected game needs

- Preselect a uniquely matched saved game window. A missing or ambiguous game
  leaves the picker available. If there are no windows, the status asks the
  player to open the game on a dialogue scene. Opening the app never starts
  speech or sends a game key.
- Reuse verified capture areas and voice choices. If a required area is
  missing, offer **Set up and start** beside the picker. Carry the chosen
  window into setup. In **Reading areas**, confirm the dialogue box, then the
  wider area where central captions can appear. Use the current dialogue scene
  for both. Choose **Read this line** to preview the dialogue without advancing
  the game. Both areas can be adjusted later in Settings.
- Show one relevant repair at a time. For example, offer the system capture
  permission when capture is blocked. On a frame timeout, offer **Retry capture**
  for the selected window. Request macOS Accessibility permission
  for automatic advancement when needed. Manual advancement requires no
  synthetic keypress.
- Preserve the initiating action. Completing required setup for Start can
  continue that start once. Editing options by choice only saves options.
  Cancel, failure or changing the target invalidates the pending start and
  stale previews. Automatic advancement requires verified game focus.

## Prepared chapters and in-game controls

- The ordinary Start action follows the visible scene and leaves confirmed
  game-voiced lines to the game. For other lines, the audio source setting
  selects prepared recordings with live fallback or live TTS only.
  A previous chapter selection must not silently restrict a new
  screen-reading session. Preserve an explicitly configured manual mode.
- In Stories, **Read this chapter** carries the selected chapter and its playback
  rules through setup, loading and return to the game. Show the chapter title
  beside the selected game in Reading so the player knows which session they started. If the required
  audio is still being prepared, explain the wait and link to the job.
  Starting another workflow must not discard completed recordings or replace
  a playing session without the player's intent. If activation fails, keep the
  previous playable selection and offer retry. When matching a chapter fails,
  offer a new match, position selection or live reading only as supported by
  the current mode.
- **Compact controls** is a reversible choice. It is an optional shortcut opened by the player, never an automatic stage of startup or playback. Keep Pause/Resume, Stop and a way back to the full window. Reuse the same session
  across full view, compact view, tray and supported shortcuts. Showing the
  strip over a game leaves focus in the game. Expanding controls is explicit
  and keeps the session running. Keep Stop reachable without global hotkeys.
- Keep **Read current line once** as a secondary action when available. Keep
  manual indexed reading directly reachable when it is how the player advances.
  Keep engine controls in Settings and the copyable Reading report in
  **Support and logs**. Show recovery controls at the point of failure, with
  a stable way to reach manual story position in manual mode. Remove the empty
  transcript before the first line, duplicate status prose and the permanent
  bottom toolbar of diagnostic actions from the everyday screen.

## Acceptance scenarios

- Give a new reader an open scene. They should find the game window, confirm
  a line and hear the next one without visiting general Settings. A window
  already chosen on Reading carries into setup. Cancelling setup never starts
  playback.
- Ask a returning player to start, hear a line, change windows and stop. Opening
  the picker leaves the session alone. Committing a different window ends the
  previous session and leaves the new one ready for an explicit start.
- Ask the player to locate page turning and then read a specific prepared
  chapter. Verify that the selected chapter and saved choices survive setup.
- Check focus loss, withdrawal of a capture permission, a closed game window,
  and a late callback after cancellation. A stopped session must never resume
  itself, and automatic continuation must not advance another application.
- On native desktop, exercise keyboard-only access, enlarged text and a screen
  reader. The selected game, current state and Stop must remain identifiable.
