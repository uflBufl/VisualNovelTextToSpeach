import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from vntts.anecdote_speech import anecdote_voice_parts
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.controller import AppController
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings


class AnecdoteSpeechTest(unittest.TestCase):
    def test_role_changes_keep_apostrophes_and_embedded_single_quotes(self):
        self.assertEqual(
            anecdote_voice_parts("X", '''"It's the 'Storm'." He pauses. "Ready?"'''),
            [("X", "It's the 'Storm'."), ("Narrator", "He pauses."), ("X", "Ready?")],
        )
        self.assertEqual(
            anecdote_voice_parts("Ada", "She smiles. “Hello!”"),
            [("Narrator", "She smiles."), ("Ada", "Hello!")],
        )
        self.assertEqual(
            anecdote_voice_parts("Ada", "«Да». Она кивает."),
            [("Ada", "Да."), ("Narrator", "Она кивает.")],
        )

    def test_plain_narration_and_incomplete_quotes_keep_the_original_route(self):
        for speaker, text in (
            ("Narrator", 'She called it "home".'),
            ("X", '"A quote without an aside."'),
            ("X", '"A line that continues'),
            ("X", '"A." He pauses. "B'),
            ("X", "An ordinary line."),
        ):
            with self.subTest(text=text):
                self.assertEqual(anecdote_voice_parts(speaker, text), [])

    def test_aside_does_not_trigger_a_missing_voice_prompt_for_the_actor(self):
        controller = AppController(AppSettings())
        backend = SimpleNamespace(
            name="test",
            prepare_playback=lambda role, text: PreparedPlayback(
                SimpleNamespace(voice_reference_id=f"voice:{role.lower()}:1"),
                None,
                None,
                None,
                "live:test",
            ),
        )
        audio = controller._prepare_live_dialogue(
            backend, "X", 'He smiles. "Hello."', "reverse1999:hero-story-plot:1"
        )
        self.assertTrue(controller._has_resolved_dialogue_voice(audio))

    def test_live_voice_parts_play_in_order_and_stop_on_interrupted_aside(self):
        controller = AppController(AppSettings())
        backend = SimpleNamespace(
            name="test",
            prepare_playback=lambda role, text: PreparedPlayback(
                (role, text), None, None, None, "live:test"
            ),
            play_prepared=Mock(
                side_effect=[
                    PlaybackOutcome(PlaybackStatus.COMPLETED, 20),
                    PlaybackOutcome(PlaybackStatus.INTERRUPTED, 10),
                ]
            ),
        )
        controller.speech_backend = backend
        text = '"All clear." He looks around. "Wait!"'
        chunk = SpeechChunk(1, "X", text, line_id="reverse1999:hero-story-plot:1")
        audio = controller._prepare_live_dialogue(backend, "X", text, chunk.line_id)
        reader = Mock()
        reader.is_playback_current.return_value = True
        controller._resolve_voice_label = Mock(return_value="voice")
        result = controller._dispatch_live_playback(reader, chunk, audio)
        self.assertFalse(result.successful)
        self.assertEqual(
            [call.args[0].payload for call in backend.play_prepared.call_args_list],
            [("X", "All clear."), ("Narrator", "He looks around.")],
        )
        plain = controller._prepare_live_dialogue(backend, "X", text, "other")
        self.assertEqual(plain.payload, ("X", text))
