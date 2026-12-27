import unittest
from pathlib import Path
from types import SimpleNamespace

from vntts_artifacts.live_sequence import LiveSequenceEvent, LiveSequencePlan

from vntts.speech.backends.fish.context import (
    FishContextIndex,
    fish_context_instructions,
    validate_fish_instruction,
)


class FishContextTests(unittest.TestCase):
    def test_previous_lines_follow_story_order_and_skip_cue_only_lines(self):
        topology = {
            "1": ("2",),
            "2": ("27",),
            "27": ("68",),
            "68": ("124",),
            "124": ("70",),
            "70": (),
        }
        self.assert_contexts(
            _plan(topology),
            (
                _line("1", "Narcissus", "First line."),
                _line("2", "Narcissus", "*panting*"),
                _line("27", "Narrator", "The crowd goes quiet."),
                _line("68", "Hedone", "[whisper] *gasp* Turn away."),
                _line("70", "Narcissus", "My name is Narcissus."),
                _line("124", "Narcissus", "[shouting] Narcissus! *gasp*"),
            ),
            {
                "27": _instruction("Narcissus: First line."),
                "68": _instruction(
                    "Narcissus: First line.", "Narrator: The crowd goes quiet."
                ),
                "70": _instruction("Hedone: Turn away.", "Narcissus: Narcissus!"),
            },
        )

    def test_choice_and_merge_do_not_choose_a_branch(self):
        topology = {
            "start": ("choice",),
            "choice": ("left", "right"),
            "left": ("merge",),
            "right": ("merge",),
            "merge": ("ending",),
            "ending": (),
        }
        self.assert_contexts(
            _plan(topology, choice="choice"),
            [
                _line(key, "Narrator", f"At {key}.")
                for key in topology
                if key != "choice"
            ],
            {
                "left": _instruction("Narrator: At start."),
                "right": _instruction("Narrator: At start."),
                "ending": _instruction("Narrator: At merge."),
            },
        )

    def test_context_stops_at_cycle_and_chapter_boundary(self):
        topology = {
            "loop-a": ("loop-b",),
            "loop-b": ("loop-a",),
            "old": ("opening",),
            "opening": ("following",),
            "following": (),
        }
        self.assert_contexts(
            _plan(topology, chapters={"opening": "new", "following": "new"}),
            [_line(key, "Narrator", f"At {key}.") for key in topology],
            {
                "loop-a": _instruction("Narrator: At loop-b."),
                "loop-b": _instruction("Narrator: At loop-a."),
                "following": _instruction("Narrator: At opening."),
            },
        )

    def test_single_lookup_reads_only_target_and_needed_predecessors(self):
        topology = {str(i): (str(i + 1),) if i < 127 else () for i in range(128)}
        lines = {
            key: _line(key, "Narrator", f"Line {key}.")
            for key in topology
            if key != "94"
        }
        lines["95"] = _line("95", "Narrator", "")
        plan = _plan(topology)
        looked_up = []

        def lookup(event):
            looked_up.append(event.line_id)
            return lines.get(event.line_id)

        expected = _instruction("Narrator: Line 92.", "Narrator: Line 93.")
        self.assertEqual(
            fish_context_instructions(plan, lines.values())["96"], expected
        )
        self.assertEqual(FishContextIndex(plan).instruction("96", lookup), expected)
        self.assertCountEqual(looked_up, ["96", "95", "94", "93", "92"])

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

    def assert_contexts(self, plan, lines, expected):
        lines_by_id = {line.line_id: line for line in lines}
        self.assertEqual(fish_context_instructions(plan, lines), expected)
        index = FishContextIndex(plan)
        for line_id in plan.event_id_by_line_id:
            with self.subTest(line_id=line_id):
                self.assertEqual(
                    index.instruction(
                        line_id, lambda event: lines_by_id.get(event.line_id)
                    ),
                    expected.get(line_id),
                )


def _instruction(*previous):
    return "\n".join(
        (
            "Use the script context below to infer the natural delivery of this scene. "
            "Produce speech only for the user message, in the assigned speaker's voice. "
            "The script context is for reference and should be left unspoken.",
            "Previous lines:",
            *previous,
        )
    )


def _line(line_id, speaker, text):
    return SimpleNamespace(line_id=line_id, speaker=speaker, text=text)


def _plan(topology, *, choice=None, chapters=None):
    chapters = chapters or {}
    events = {
        line_id: LiveSequenceEvent(
            line_id,
            chapters.get(line_id, "chapter"),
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
