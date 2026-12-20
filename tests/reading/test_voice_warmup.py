import unittest
from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.voice_warmup import VoiceWarmup
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


def chapter(next_speaker):
    matcher = DialogueMatcher(
        (
            ChapterDialogue("current", "1", 1, "Ada", "Ready?", "a" * 64),
            ChapterDialogue("next", "1", 2, next_speaker, "Yes.", "b" * 64),
        )
    )
    matcher.select_line_id("current")
    return matcher


class VoiceWarmupTest(unittest.TestCase):
    def setUp(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice(name, name.lower()) for name in ("Ada", "Bea", "Cora")]
        )
        self.app = SimpleNamespace(
            shutdown_requested=Event(),
            voice_router=SimpleNamespace(registry=registry),
            speech_backend=Mock(),
            speech_executor=Mock(),
            audio_routing=Mock(),
            dialogue_matcher=chapter("Bea"),
        )
        self.app.audio_routing.needs_live_voice.return_value = True
        self.app.speech_executor.submit.side_effect = lambda *_: Future()
        self.warmup = VoiceWarmup(self.app, lookahead_rows=2)

    def test_one_route_check_and_updated_chapter_without_changing_position(self):
        first = self.app.dialogue_matcher.current_match
        self.assertTrue(self.warmup.observe("Ada", "Ready?"))
        self.app.audio_routing.needs_live_voice.assert_called_once_with("Ada", "Ready?")
        self.assertIs(self.app.dialogue_matcher.current_match, first)

        self.app.dialogue_matcher = chapter("Cora")
        current = self.app.dialogue_matcher.current_match
        self.assertTrue(self.warmup.observe("Ada", "Ready?"))
        self.assertIs(self.app.dialogue_matcher.current_match, current)
        prime = self.app.speech_backend.prime
        self.assertEqual(
            self.app.speech_executor.submit.call_args_list,
            [call(prime, "Ada"), call(prime, "Bea"), call(prime, "Cora")],
        )

    def test_owned_line_only_primes_observed_voice_even_with_inline_completion(self):
        completed = Future()
        completed.set_result(None)
        self.app.speech_executor.submit.side_effect = None
        self.app.speech_executor.submit.return_value = completed
        self.assertTrue(self.warmup.observe("Ada", "Ready?", include_next=False))
        self.assertFalse(self.warmup.observe("Ada", "Ready?", include_next=False))
        self.app.speech_executor.submit.assert_called_once_with(
            self.app.speech_backend.prime, "Ada"
        )
        self.assertEqual(self.warmup.pending(), ())
