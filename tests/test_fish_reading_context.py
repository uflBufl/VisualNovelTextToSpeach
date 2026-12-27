import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests import test_controller_transition_observation as fixtures
from tests.reading.sequence.test_cursor import plan_input, write_story
from tests.story_fixtures import write_synthetic_game_pack
from vntts.audio.playback import PreparedPlayback
from vntts.controller import AppController
from vntts.generated_audio import LiveFallbackDecision
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import PendingGeneratedAudioRoute
from vntts.reading.content.discovery import discover_prepared_audio
from vntts.reading.content.snapshot import PreparedAudioSnapshot
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.sequence.cursor import write_live_sequence_plan
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings
from vntts.speech.backends.fish.context import fish_context_instructions
from vntts.speech.backends.fish.model import (
    DRAMA_REPO,
    MODEL_GGUF_IDENTITY,
    MODEL_GGUF_Q8_IDENTITY,
)
from vntts.speech.contracts import SpeechBackendCapabilities


class FishReadingContextTests(unittest.TestCase):
    def controller(self, root):
        story = root / "story-index.jsonl"
        path = root / "live-sequence-plan.json"
        write_story(story)
        plan = write_live_sequence_plan(path, plan_input(), story)
        matcher = DialogueMatcher.load_optional(story)
        controller = AppController(
            AppSettings(),
            dialogue_matcher=matcher,
            status_handler=Mock(),
            error_handler=Mock(),
        )
        controller.navigation.plan = plan
        backend = SimpleNamespace(
            name="fish-s2-pro",
            capabilities=SpeechBackendCapabilities(True, True, True),
            model_name="fish-s2-pro",
            generation_profile="default",
            prepare_playback=Mock(
                return_value=PreparedPlayback(object(), 0, 0, None, "live:fish")
            ),
            materialize_prepared=lambda audio, **_kwargs: audio,
        )
        controller.speech_backend = backend
        return controller, backend, path, plan, matcher

    def test_first_live_lookup_reads_only_the_requested_scene(self):
        fixture = fixtures.ControllerTransitionObservationTest()
        self.addCleanup(fixture.doCleanups)
        controller, lines = fixture.controller(
            [f"Dialogue number {i}." for i in range(128)]
        )
        target = lines[96]
        store = controller.dialogue_matcher.store
        expected = fish_context_instructions(controller.navigation.plan, lines)
        with patch.object(store, "line_for_id", wraps=store.line_for_id) as lookup:
            prompt = controller.audio_routing.fish_context.instruction(
                target.text, target.line_id
            )
        self.assertEqual(prompt, expected[target.line_id])
        self.assertEqual(
            [call.args[0] for call in lookup.call_args_list],
            [target.line_id, lines[95].line_id, lines[94].line_id],
        )

    def test_context_tracks_the_current_rows_and_plan_even_when_ids_are_reused(self):
        with TemporaryDirectory() as temporary:
            controller, _, _, plan, matcher = self.controller(Path(temporary))
            first, target = matcher.dialogue
            context = controller.audio_routing.fish_context

            def prompt():
                return context.instruction(target.text, target.line_id)

            self.assertIn(first.text, prompt())
            text = "A revised opening."
            revised = replace(
                first, text=text, text_sha256=sha256(text.encode()).hexdigest()
            )
            for bad in (
                replace(first, chapter="other"),
                replace(first, text=text),
                replace(first, line_id="other"),
            ):
                with (
                    self.subTest(bad=bad),
                    patch.object(
                        matcher.store,
                        "line_for_id",
                        side_effect=lambda key: (
                            target if key == target.line_id else bad
                        ),
                    ),
                ):
                    self.assertIsNone(prompt())
            controller.dialogue_matcher = DialogueMatcher((revised, target))
            self.assertIn(text, prompt())
            disconnected = replace(plan.events["event-transition"], successors=())
            controller.navigation.plan = replace(
                plan, events=plan.events | {"event-transition": disconnected}
            )
            self.assertIsNone(prompt())

    def test_prefetch_and_visible_line_share_the_exact_context(self):
        with TemporaryDirectory() as temporary:
            controller, backend, _path, plan, matcher = self.controller(Path(temporary))
            line = matcher.line_for_id("synthetic:chapter-1:3")
            expected = fish_context_instructions(plan, matcher.dialogue)[line.line_id]
            self.assertEqual(
                controller.audio_routing.prepare_successor(
                    backend, line, cancelled=lambda: False
                ),
                "prepared",
            )
            controller.audio_routing.prepare_chunk(
                SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
            )
            self.assertEqual(
                backend.prepare_playback.call_args_list,
                [unittest.mock.call(line.speaker, line.text, instruction=expected)] * 2,
            )
            controller.error_handler.assert_not_called()

    def test_drama_and_gguf_reading_skip_scene_lookup(self):
        with TemporaryDirectory() as temporary:
            controller, backend, _, _, matcher = self.controller(Path(temporary))
            line = matcher.line_for_id("synthetic:chapter-1:3")
            controller.audio_routing.fish_context.instruction = Mock()
            for model in (DRAMA_REPO, MODEL_GGUF_IDENTITY, MODEL_GGUF_Q8_IDENTITY):
                backend.model_name = model
                backend.prepare_playback.reset_mock()
                controller.audio_routing.prepare_live_dialogue(
                    backend, line.speaker, line.text, line.line_id
                )
                backend.prepare_playback.assert_called_once_with(
                    line.speaker, line.text
                )
            controller.audio_routing.fish_context.instruction.assert_not_called()

    def test_generic_and_partial_text_and_other_engines_stay_contextless(self):
        with TemporaryDirectory() as temporary:
            controller, backend, _path, _plan, matcher = self.controller(
                Path(temporary)
            )
            line = matcher.line_for_id("synthetic:chapter-1:1")
            for text, line_id, engine in (
                (line.text, None, "fish-s2-pro"),
                ("First", line.line_id, "fish-s2-pro"),
                (line.text, "missing", "fish-s2-pro"),
                (line.text, line.line_id, "moss-tts"),
            ):
                with self.subTest(text=text, line_id=line_id, engine=engine):
                    backend.name = engine
                    backend.prepare_playback.reset_mock()
                    controller.audio_routing.prepare_live_dialogue(
                        backend, line.speaker, text, line_id
                    )
                    backend.prepare_playback.assert_called_once_with(line.speaker, text)

    def test_context_works_with_sequence_playback_disabled_and_is_loaded_once(self):
        with TemporaryDirectory() as temporary:
            controller, backend, path, plan, matcher = self.controller(Path(temporary))
            controller.navigation.plan = None
            controller.settings = controller.settings.updated(
                story_index=str(path.parent / "story-index.jsonl"),
                live_sequence_plan=str(path),
                live_sequence_mode="off",
            )
            controller.live_sequence_plan_factory = Mock(return_value=plan)
            line = matcher.line_for_id("synthetic:chapter-1:3")
            controller.audio_routing.prepare_live_dialogue(
                backend, line.speaker, line.text, line.line_id
            )
            controller.dialogue_matcher = DialogueMatcher(matcher.store)
            controller.audio_routing.prepare_live_dialogue(
                backend, line.speaker, line.text, line.line_id
            )
            self.assertTrue(backend.prepare_playback.call_args.kwargs["instruction"])
            controller.live_sequence_plan_factory.assert_called_once()
            self.assertIsNone(controller.navigation.plan)

            controller.audio_routing.fish_context.invalidate()
            controller.live_sequence_plan_factory.reset_mock()
            controller.audio_routing.prepare_live_dialogue(
                backend, line.speaker, line.text, line.line_id
            )
            controller.live_sequence_plan_factory.assert_called_once()

    def test_pending_and_explicit_fallback_use_the_same_context_callback(self):
        with TemporaryDirectory() as temporary:
            controller, live, _path, plan, matcher = self.controller(Path(temporary))
            line = matcher.line_for_id("synthetic:chapter-1:3")
            expected = fish_context_instructions(plan, matcher.dialogue)[line.line_id]
            library = Mock(runtime_progress=True)
            library.find_audio_event_omission.return_value = None
            library.find_with_preflight.return_value = None, "not-found"
            library.find_live_fallback.return_value = None
            backend = GeneratedAudioFallbackBackend(
                live, library, matcher, audio_output=Mock()
            )
            backend.prepare_live_dialogue = (
                controller.audio_routing.prepare_live_dialogue
            )
            route = backend.prepare_route(line.speaker, line.text, line_id=line.line_id)
            self.assertIsInstance(route, PendingGeneratedAudioRoute)
            decision = LiveFallbackDecision(
                "vntts.authoring-live-fallback-decision",
                1,
                "generated_audio_rejected",
                "fish-s2-pro",
                "fish-s2-pro",
                "default",
                "queue",
                line.line_id,
                line.text_sha256,
                line.speaker,
                "Narrator",
                None,
                "now",
                "a" * 64,
            )
            library.find_live_fallback.return_value = decision
            backend.resolved_pending_route(route)
            backend.prepare_route(line.speaker, line.text, line_id=line.line_id)
            self.assertEqual(
                live.prepare_playback.call_args_list,
                [unittest.mock.call("Narrator", line.text, instruction=expected)] * 2,
            )

    def test_discovered_pack_admits_context_plan_and_ignores_changed_component(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack, line_id, _text, digest, _wav = write_synthetic_game_pack(
                root, include_sequence=True
            )
            source = discover_prepared_audio(game_pack=pack).sources[0]
            self.assertIsNotNone(source.context_plan)
            library = PreparedAudioSnapshot((source,)).library_for(lambda _entry: True)
            self.assertFalse(library.has_rendered_audio_events(line_id, digest))
            sequence = root / "live-sequence.json"
            sequence.write_text(sequence.read_text() + "\n")
            warnings = []
            source = discover_prepared_audio(
                game_pack=pack, warn=warnings.append
            ).sources[0]
            self.assertIsNone(source.context_plan)
            self.assertTrue(source.library.has_entry(line_id, digest))
            self.assertTrue(any("context" in message for message in warnings))

    def test_context_requires_agreement_within_the_selected_revision(self):
        with TemporaryDirectory() as temporary:
            controller, _, _, plan, matcher = self.controller(Path(temporary))
            controller.navigation.plan = None
            first, target = matcher.dialogue
            context = controller.audio_routing.fish_context
            other = DialogueMatcher((replace(first, speaker="Bea"), target))

            def source(store, revision):
                return SimpleNamespace(
                    context_plan=plan,
                    store=store,
                    scope=("synthetic", revision),
                    content_sha256=revision,
                )

            catalog = SimpleNamespace(
                store=matcher.store, revision=SimpleNamespace(source_sha256="current")
            )
            current = source(matcher.store, "current")
            controller.prepared_audio.current = Mock(
                snapshot=PreparedAudioSnapshot(
                    (current, source(other.store, "older")), catalogs=(catalog,)
                )
            )
            self.assertIn(
                "Ada: First line.", context.instruction(target.text, target.line_id)
            )
            for store in (other.store, DialogueMatcher((target,)).store):
                with self.subTest(store=store):
                    controller.prepared_audio.current.snapshot = PreparedAudioSnapshot(
                        (current, source(store, "current")), catalogs=(catalog,)
                    )
                    self.assertIsNone(context.instruction(target.text, target.line_id))

    def test_discovered_context_requires_one_current_story_revision(self):
        with TemporaryDirectory() as temporary:
            controller, backend, _path, plan, matcher = self.controller(Path(temporary))
            controller.navigation.plan = None
            line = matcher.line_for_id("synthetic:chapter-1:3")
            source = SimpleNamespace(
                context_plan=plan,
                store=matcher.store,
                scope=("synthetic", "revision"),
                content_sha256="revision",
            )
            controller.prepared_audio.current = Mock(
                snapshot=PreparedAudioSnapshot((source,))
            )
            controller.audio_routing.prepare_live_dialogue(
                backend, line.speaker, line.text, line.line_id
            )
            self.assertTrue(backend.prepare_playback.call_args.kwargs["instruction"])
            backend.prepare_playback.reset_mock()
            conflicting = SimpleNamespace(
                **{**vars(source), "scope": ("synthetic", "other")}
            )
            controller.prepared_audio.current.snapshot = PreparedAudioSnapshot(
                (source, conflicting)
            )
            controller.audio_routing.prepare_live_dialogue(
                backend, line.speaker, line.text, line.line_id
            )
            backend.prepare_playback.assert_called_once_with(line.speaker, line.text)
