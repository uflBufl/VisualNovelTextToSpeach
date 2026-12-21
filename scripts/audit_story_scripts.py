"""Compare a Reverse: 1999 story index with the authored Unity story scripts."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from r1999extractor.story_index import (
    Reverse1999StoryError,
    StoryLine,
    _load_unity_environment,
    find_story_bundle,
    parse_story_document,
)
from vntts_artifacts.story_index import (
    STORY_INDEX_SCHEMA,
    STORY_INDEX_SCHEMA_VERSION,
    StoryIndexError,
)

STEP_PREFIX = "json_story_step_"
GROUP_PREFIX = "json_story_group_"


@dataclass(frozen=True)
class IndexLine:
    line_id: str
    chapter: str
    text: str
    speaker: str
    story_order: int | None


@dataclass
class Audit:
    example_limit: int
    issues: Counter[str] = field(default_factory=Counter)
    examples: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    bundle_scripts: int = 0
    compared_scripts: int = 0
    compared_lines: int = 0
    empty_scripts: list[str] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)
    outside_scope: Counter[str] = field(default_factory=Counter)

    def issue(self, category: str, example: str) -> None:
        self.issues[category] += 1
        if len(self.examples[category]) < self.example_limit:
            self.examples[category].append(example)

    def print_summary(self) -> None:
        print(
            f"Compared {self.compared_lines:,} lines across {self.compared_scripts:,} "
            f"of {self.bundle_scripts:,} Unity scripts."
        )
        print(
            f"Unity scripts without eligible English lines = {len(self.empty_scripts):,}"
        )
        if self.empty_scripts and self.example_limit:
            print(f"  {', '.join(self.empty_scripts[: self.example_limit])}")
        if self.outside_scope:
            print(
                f"Index rows from other source types = {self.outside_scope.total():,}"
            )
            for kind, count in sorted(self.outside_scope.items()):
                print(f"  {kind} = {count:,}")
        for category, count in sorted(self.issues.items()):
            print(f"{category} = {count:,}")
            for example in self.examples[category]:
                print(f"  {example}")
        print("FAIL" if self.issues else "PASS")


def read_index(path: Path, audit: Audit) -> dict[str, dict[int, IndexLine]]:
    by_script: dict[str, dict[int, IndexLine]] = defaultdict(dict)
    with path.open(encoding="utf-8") as stream:
        metadata = json.loads(stream.readline())
        if not isinstance(metadata, dict) or (
            metadata.get("record_type"),
            metadata.get("schema"),
            metadata.get("schema_version"),
            metadata.get("game"),
            metadata.get("language"),
        ) != (
            "metadata",
            STORY_INDEX_SCHEMA,
            STORY_INDEX_SCHEMA_VERSION,
            "Reverse: 1999",
            "en",
        ):
            raise ValueError(f"Expected an English Reverse: 1999 story index at {path}")
        line_count = 0
        for row_number, raw in enumerate(stream, start=2):
            line_count += 1
            try:
                row = json.loads(raw)
                if not isinstance(row, dict) or row.get("record_type") != "line":
                    raise ValueError("expected a line record")
                source = row.get("source")
                if not isinstance(source, str) or not source.startswith(STEP_PREFIX):
                    audit.outside_scope[str(row.get("source_kind", "unknown"))] += 1
                    continue
                sequence = row["sequence"]
                if type(sequence) is not int:
                    raise ValueError("expected an integer sequence")
                line_id, chapter, text, speaker = (
                    row[key] for key in ("line_id", "chapter", "text", "speaker")
                )
                if not all(
                    isinstance(value, str)
                    for value in (line_id, chapter, text, speaker)
                ):
                    raise ValueError(
                        "expected string line_id, chapter, text and speaker"
                    )
                order = row.get("story_order")
                if type(order) is not int:
                    audit.issue(
                        "Invalid index graph order", f"{source}, step {sequence}"
                    )
                    order = None
                if sequence in by_script[source]:
                    audit.issue("Duplicate index step ID", f"{source}, step {sequence}")
                    continue
                by_script[source][sequence] = IndexLine(
                    line_id, chapter, text, speaker, order
                )
            except (KeyError, ValueError) as error:
                raise ValueError(
                    f"Invalid index row {path}:{row_number}: {error}"
                ) from error
        if metadata.get("line_count") != line_count:
            raise ValueError(f"Index line count does not match metadata in {path}")
    return by_script


def read_bundle(bundle: Path) -> tuple[dict[str, str], set[str]]:
    scripts: dict[str, str] = {}
    duplicates = set()
    for obj in _load_unity_environment(bundle).objects:
        if obj.type.name != "TextAsset":
            continue
        try:
            asset = obj.read()
        except Exception as error:
            raise Reverse1999StoryError(
                f"Unable to read a TextAsset in {bundle}: {error}"
            ) from error
        if asset.m_Name.startswith((STEP_PREFIX, GROUP_PREFIX)):
            if asset.m_Name in scripts:
                duplicates.add(asset.m_Name)
            scripts[asset.m_Name] = asset.m_Script
    return scripts, duplicates


def compare_script(
    source: str, expected: list[StoryLine], indexed: dict[int, IndexLine], audit: Audit
) -> None:
    expected_ids = {line.sequence for line in expected}
    seen_orders = set()
    last_order = None
    for line in expected:
        label = f"{source}, step {line.sequence}"
        actual = indexed.get(line.sequence)
        if actual is None:
            audit.issue("Missing index step", label)
            continue
        audit.compared_lines += 1
        for key in ("line_id", "chapter", "text", "speaker"):
            if getattr(actual, key) != getattr(line, key):
                audit.issue(f"Different {key}", label)
        # Config enrichment offsets story_order by episode or collection.
        order = actual.story_order
        if order is None:
            continue
        if order in seen_orders:
            audit.issue("Duplicate index graph order", label)
        elif last_order is not None and order < last_order:
            audit.issue("Different graph order", label)
        seen_orders.add(order)
        last_order = order
    for sequence in sorted(indexed.keys() - expected_ids):
        audit.issue("Extra index step", f"{source}, step {sequence}")


def audit_scripts(
    story_index: Path,
    bundle: Path,
    *,
    include_non_speakable: bool = False,
    example_limit: int = 5,
) -> Audit:
    audit = Audit(example_limit)
    imported = read_index(story_index, audit)
    scripts, duplicates = read_bundle(bundle)
    sources = sorted(source for source in scripts if source.startswith(STEP_PREFIX))
    if not sources:
        raise Reverse1999StoryError(f"No {STEP_PREFIX}* assets in {bundle}")
    audit.bundle_scripts = len(sources)
    for source in sources:
        indexed = imported.pop(source, {})
        group = GROUP_PREFIX + source.removeprefix(STEP_PREFIX)
        try:
            duplicate = next(
                (name for name in (source, group) if name in duplicates), None
            )
            if duplicate is not None:
                raise ValueError(f"duplicate asset {duplicate}")
            if group not in scripts:
                raise ValueError(f"missing graph {group}")
            group_document = json.loads(scripts[group].lstrip("\ufeff"))
            if group_document is None:
                raise ValueError(f"null graph {group}")
            document = json.loads(scripts[source].lstrip("\ufeff"))
            expected = parse_story_document(
                document,
                source,
                include_non_speakable=include_non_speakable,
                group_document=group_document,
            )
            if document and isinstance(document[0], str):
                audit.labels[source.removeprefix(STEP_PREFIX)] = document[0]
        except (ValueError, Reverse1999StoryError) as error:
            audit.issue(
                "Skipped Unity script with unusable source", f"{source} ({error})"
            )
            continue
        if expected or indexed:
            audit.compared_scripts += 1
        else:
            audit.empty_scripts.append(source)
        compare_script(source, expected, indexed, audit)
    for source, indexed in sorted(imported.items()):
        audit.issue(
            "Index script missing from Unity bundle",
            f"{source}, {len(indexed):,} lines",
        )
    return audit


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--story-index", type=Path, required=True)
    parser.add_argument(
        "--configs",
        type=Path,
        help="Also check managed catalog membership, replay links and localized config rows.",
    )
    parser.add_argument(
        "--bundle", type=Path, help="Use this Unity bundle instead of auto-discovery."
    )
    parser.add_argument(
        "--include-non-speakable",
        action="store_true",
        help="Match indexes imported with the extractor's --include-non-speakable option.",
    )
    parser.add_argument(
        "--examples", type=int, default=5, help="Examples to print per finding."
    )
    options = parser.parse_args(arguments)
    if options.examples < 0:
        parser.error("--examples must be non-negative")
    try:
        bundle = options.bundle or find_story_bundle()
        if bundle is None:
            raise Reverse1999StoryError(
                "Unable to find the installed story bundle. Pass --bundle."
            )
        bundle = bundle.expanduser().resolve()
        print(f"Unity bundle = {bundle}", flush=True)
        audit = audit_scripts(
            options.story_index.expanduser(),
            bundle,
            include_non_speakable=options.include_non_speakable,
            example_limit=options.examples,
        )
        if options.configs:
            from scripts.audit_story_catalog import audit_catalog

            audit_catalog(
                options.story_index.expanduser(),
                options.configs.expanduser(),
                audit.issue,
                labels=audit.labels,
                empty_scripts=frozenset(audit.empty_scripts),
                include_non_speakable=options.include_non_speakable,
            )
    except (OSError, ValueError, Reverse1999StoryError, StoryIndexError) as error:
        print(f"FAIL\n{error}", file=sys.stderr)
        return 2
    audit.print_summary()
    return int(bool(audit.issues))


if __name__ == "__main__":
    raise SystemExit(main())
