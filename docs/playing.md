# Player guide

## Installation and permissions

If you have a packaged build, keep the complete bundle intact. On Windows,
extract the whole archive, then launch its executable from the extracted folder.
For the current checkout, see [Source build](development.md#source-build).
Package maintainers can check the [release requirements](release-speech-runtime.md).

| Platform | Capture and permissions |
| --- | --- |
| Windows 10 version 2004 (build 19041) or later | Run in an interactive desktop session. Use a visible game window in windowed or borderless mode. Minimized and exclusive-fullscreen windows may be unavailable. |
| macOS 14 or later | In **Privacy & Security**, grant **Screen & System Audio Recording** to the app or terminal that launches it, then restart. Grant **Accessibility** to use auto advance. In the desktop app, **Cmd+Shift+H** reads the current line and **Cmd+Shift+L** starts or stops reading. Change either combination in **Settings > Keyboard shortcuts**. |
| Linux X11 | Run in an interactive X11 desktop with `DISPLAY` set. Capture is best effort. Native Wayland and headless sessions are unsupported. |

## Read as you play

For live speech, download a model in **Settings > Models**, then select it in
Reading setup. If its files are removed later, download it again in the same
Settings section.

1. Open a dialogue scene and select the window under **Capture source** on
   **Reading**. Opening the list refreshes the available windows. **Screen
   region** is available when you want to capture a fixed area without auto
   advance.
2. Choose **Start reading**. If prompted, choose **Set up and start**. In
   **Reading areas**, mark the dialogue and speaker regions, then mark a wider
   **Story area** that covers the centre of the scene and the whole dialogue
   box. You can mark it before a central caption appears.
3. Select **Read this line** to hear a preview, then **Save and start reading**.
   Use **Check readiness** to troubleshoot capture, OCR or audio output.

Use **Read once** while Reading is stopped to speak the visible line. During a
session, **Compact** keeps playback controls and the current or last line in a
small floating panel. **Open Reading** returns to the main controls. Pause
interrupts the current line and may replay it from the beginning when resumed.
Stop clears the reading session and its queued speech. Changing the capture
source stops the session, so start reading again after switching windows.

For auto advance, select a game window and keep it focused. VNTTS sends the
configured key after speech completes and checks that the dialogue changes. If
it asks you to advance manually, turn the page in the game. Disable auto
advance or pause before an in-game choice when using ordinary OCR reading.
After the game UI moves or changes size, check the saved reading areas and
recalibrate if text is clipped or missed.

## Generate story audio

1. Open **Stories**. Choose detected content or use **Find game** or **Game
   folder...** to locate an installed Reverse: 1999 copy. **Extracted
   content...** accepts an existing local extraction.
2. Select the stories you want and an installed model under **Generate with**.
   Additional models are available in **Settings > Models**.
3. Select **Choose voices** and review the narrator and character voices. The
   summary shows reusable recordings, new work and known failures. After
   changing voices or engine, review the updated summary.
4. Select **Generate audio**. The estimated time covers generation
   and may change as lines finish. Final checks and repairs can take additional
   time. Cancel keeps finished work. Reopen the selection and choose
   **Resume generation** to continue.
5. In **Generation results**, review flagged recordings if needed. If a
   recording sounds right and **Use recording** is available, select it to use
   that recording. Open any story in the game and select **Read**. VNTTS finds
   compatible saved audio for the story on screen, including after a restart.

The current-dialogue card identifies the audio used for the line. Saved audio
keeps its recorded voice. **Voices > Edit voices...** selects the live fallback voice.
To revoice saved audio, select **Regenerate audio** in Stories with the desired
voice choices.

## Choose where speech comes from

VNTTS leaves lines with confirmed original speech to the game, including when
you choose **Read current line**. In Settings, **Audio source** controls the
remaining lines. **Prepared audio, then live TTS** uses a matching prepared
recording when available. **Live TTS only** synthesizes those lines as you play.
A manual character voice or the Narrator force-live option can override
prepared audio.

A game pack can supply the story index, voices and optional prepared audio. Set
it in the game profile or in Settings. See [Game packs](game-packs.md) for pack
validation and [Speech engines](speech-engines.md) for voice setup.
