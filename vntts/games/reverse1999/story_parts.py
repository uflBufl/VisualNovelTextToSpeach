"""Find numbered scenes left out of the game's opening and closing story fields."""

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

_PREFIX = "json_story_step_"
# The first field of a step document is the author's series, stage and
# optional part, e.g. 【3.8】世纪末尺度13.2. Asset IDs need not be consecutive.
_LABEL = re.compile(r"(【[^】]+】.+?)([0-9]+)(?:\.([0-9]+))?")


def story_labels(root: Path) -> dict[str, str]:
    from r1999extractor.story_index import (
        _load_unity_environment,
        find_story_bundle,
    )

    bundle = find_story_bundle(root)
    if not bundle:
        return {}
    labels = {}
    decoder = json.JSONDecoder()
    for obj in _load_unity_environment(bundle).objects:
        if obj.type.name != "TextAsset":
            continue
        asset = obj.read()
        if asset.m_Name.startswith(_PREFIX):
            # The extractor already parsed the entire script. Only read the
            # first array item here, including scripts without spoken lines.
            raw = asset.m_Script.lstrip("\ufeff \n\t\r")
            if raw.startswith("["):
                label, _ = decoder.raw_decode(raw[1:].lstrip())
                if isinstance(label, str):
                    labels[asset.m_Name.removeprefix(_PREFIX)] = label
    return labels


class StoryParts:
    def __init__(
        self,
        labels: Mapping[str, str],
        available: set[str] | None = None,
        levels: Iterable[Sequence[int]] = (),
    ):
        self.stage: dict[str, tuple[str, int]] = {}
        self.parts: dict[tuple[str, int], list[str]] = {}
        groups: dict[tuple[str, int], dict[int, list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for key, label in labels.items():
            match = _LABEL.fullmatch(label)
            if match:
                series, number, part = match.groups()
                groups[series, int(number)][int(part or 1)].append(key)
        # Two levels can have different names in the game but share the same
        # stage number in the editor. Explicit boundaries always win.
        owners = {str(key): tuple(row) for row in levels for key in row if key}
        for stage, group in groups.items():
            if sorted(group) != list(range(1, len(group) + 1)):
                continue
            ordered = []
            for number in sorted(group):
                choices = group[number]
                # An empty placeholder can have the same label as the final
                # script. Two playable versions do not prove a unique route.
                if len(choices) > 1 and available is not None:
                    choices = [key for key in choices if key in available]
                if len(choices) != 1:
                    break
                ordered.extend(choices)
            else:
                if len({owners[k] for k in ordered if k in owners}) > 1:
                    continue
                self.parts[stage] = ordered
                for key in ordered:
                    self.stage[key] = stage

    def expand(self, assets: Sequence[str | int]) -> list[str]:
        explicit = list(dict.fromkeys(str(x) for x in assets if x))
        if not explicit or (stage := self.stage.get(explicit[0])) is None:
            return explicit
        ordered = self.parts[stage]
        if [key for key in ordered if key in explicit] != explicit:
            return explicit
        return ordered
