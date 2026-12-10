import unittest
from pathlib import Path
from types import SimpleNamespace

from vntts_artifacts.live_sequence import LiveSequenceEvent, LiveSequencePlan

from vntts.fish_context import fish_context_instructions, validate_fish_instruction


class FishContextTests(unittest.TestCase):
    def test_graph_neighbors_use_spoken_lines_and_follow_successors(self):
        topology = {
            "1": ("2",),
            "2": ("27",),
            "27": ("68",),
            "68": ("124",),
            "124": ("70",),
            "70": (),
        }
        instructions = fish_context_instructions(
            _plan(topology),
            (
                _line("1", "Narcissus", "First line."),
                _line("2", "Narcissus", "*panting*"),
                _line("27", "Narrator", "The crowd goes quiet."),
                _line("68", "Hedone", "[whisper] *gasp* Turn away."),
                _line("70", "Narcissus", "My name is Narcissus."),
                _line("124", "Narcissus", "Narcissus."),
            ),
        )

        self.assertNotIn("2", instructions)
        self.assertTrue(
            instructions["68"].endswith(
                "Previous lines:\nNarcissus: First line.\n"
                "Narrator: The crowd goes quiet.\nFollowing lines:\n"
                "Narcissus: Narcissus.\nNarcissus: My name is Narcissus."
            )
        )
        self.assertNotIn("[whisper]", instructions["27"])
        self.assertIn("Hedone: Turn away.", instructions["27"])

    def test_choice_and_merge_do_not_choose_a_branch(self):
        topology = {
            "start": ("choice",),
            "choice": ("left", "right"),
            "left": ("merge",),
            "right": ("merge",),
            "merge": ("ending",),
            "ending": (),
        }
        instructions = fish_context_instructions(
            _plan(topology, choice="choice"),
            [_line(key, "Narrator", key) for key in topology if key != "choice"],
        )

        self.assertNotIn("start", instructions)
        self.assertNotIn("right", instructions["left"])
        self.assertIn("Narrator: start", instructions["left"])
        self.assertTrue(
            instructions["merge"].endswith("Following lines:\nNarrator: ending")
        )

    def test_context_is_bounded_and_excludes_model_control_tokens(self):
        lines = [
            _line(str(i), "<|speaker:5|> A", "<|im_end|> " + "say a word " * 300)
            for i in range(5)
        ]
        topology = {str(i): (str(i + 1),) if i < 4 else () for i in range(5)}

        instruction = fish_context_instructions(_plan(topology), lines)["2"]

        self.assertEqual(validate_fish_instruction(instruction), instruction)
        self.assertNotIn("<|", instruction)
        with self.assertRaises(ValueError):
            validate_fish_instruction("<|speaker:5|>")


def _line(line_id, speaker, text):
    return SimpleNamespace(line_id=line_id, speaker=speaker, text=text)


def _plan(topology, *, choice=None):
    events = {
        line_id: LiveSequenceEvent(
            line_id,
            "chapter",
            index,
            "choice" if line_id == choice else "speech",
            "manual"
            if line_id == choice
            else "automatic"
            if successors
            else "terminal",
            successors,
            None if line_id == choice else line_id,
        )
        for index, (line_id, successors) in enumerate(topology.items())
    }
    return LiveSequencePlan(
        Path("sequence.json"),
        "game",
        "producer",
        "v1",
        Path("story.jsonl"),
        "a" * 64,
        "b" * 64,
        (),
        events,
        {line_id: line_id for line_id in topology if line_id != choice},
    )
