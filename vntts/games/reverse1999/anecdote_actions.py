"""Manual steps, linked documents and click navigation for Reverse: 1999 anecdotes."""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from html import unescape
from pathlib import Path

from vntts.anecdote_speech import ANECDOTE_LINE_PREFIX
from vntts.application_directories import get_config_directory
from vntts.capture.targets import WindowCaptureTarget
from vntts.dialog import is_symbol_only_text, symbol_text_key
from vntts.dialog_capture import CapturedDialogFrame
from vntts.games.reverse1999.layout import anecdote_click_window_matches
from vntts.json_types import decode_json
from vntts.path_safety import read_regular_text
from vntts.reading.advance.request import AutoAdvanceAttempt
from vntts.reading.advance_click import ClickContinueResult, click_continue
from vntts.reading.documents import ReadingDocument


@dataclass
class AnecdoteScript:
    hints: dict[str, str] = field(default_factory=dict)
    silent_after: dict[str, tuple[str, str]] = field(default_factory=dict)
    ellipsis_after: dict[str, tuple[str, str]] = field(default_factory=dict)
    word_after_heading: set[str] = field(default_factory=set)
    confirmation_after: dict[str, tuple[str, str]] = field(default_factory=dict)
    documents_after: dict[str, tuple[ReadingDocument, ...]] = field(
        default_factory=dict
    )


def _document_text(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    return unescape(re.sub(r"<[^>]+>", "", text)).strip()


def _introduction_documents(
    rows: Iterable[list[object]], language: Mapping[str, str]
) -> dict[str, ReadingDocument]:
    documents: dict[str, ReadingDocument] = {}
    for row in rows:
        if not isinstance(row, list) or len(row) < 4:
            continue
        entry_id = str(row[0])
        title = _document_text(language.get(str(row[1]), ""))
        text = _document_text(language.get(str(row[3]), ""))
        if title and text:
            documents[entry_id] = ReadingDocument(
                f"reverse1999:hero-story-introduce:{entry_id}", title, text
            )
    return documents


def anecdote_script(
    rows: Iterable[list[object]],
    language: Mapping[str, str],
    *,
    introduction_rows: Iterable[list[object]] = (),
) -> AnecdoteScript:
    # The speech index omits control rows. Plot IDs are not monotone, so
    # associate each action with the preceding entry in *script* order.
    previous: dict[str, str] = {}
    headings: set[str] = set()
    ending_confirmation: dict[str, tuple[str, str]] = {}
    script = AnecdoteScript()
    hints = script.hints
    documents = _introduction_documents(introduction_rows, language)
    for row in rows:
        if not isinstance(row, list) or len(row) < 8:
            continue
        plot, chapter, kind = str(row[0]), str(row[1]), row[2]
        line_id = previous.get(chapter)
        current = f"{ANECDOTE_LINE_PREFIX}{plot}"
        if kind in ("dialog", "aside", "location"):
            text = re.sub(r"<[^>]+>", "", language.get(str(row[5]), ""))
            if kind == "location":
                headings.add(current)
            # Only an unambiguous word start rules out an ellipsis. Another
            # chapter may begin with a prompt or a slowly typed "... wait".
            if (
                line_id
                and line_id in headings
                and line_id not in hints
                and kind == "aside"
                and text.lstrip()[:1].isalnum()
            ):
                script.word_after_heading.add(line_id)
            if line_id and line_id not in hints and is_symbol_only_text(text):
                key = symbol_text_key(text)
                if kind == "aside" and key == "...":
                    script.ellipsis_after[line_id] = (current, key)
                elif kind == "dialog":
                    script.silent_after[line_id] = (current, key)
            previous[chapter] = current
            continue
        if not line_id:
            continue
        label = language.get(str(row[5]), "").strip()
        if (
            kind == "system"
            and line_id in hints
            and label.startswith("Choice Completed: ")
        ):
            script.confirmation_after[line_id] = (current, label)
        # A system row just before an ending belongs to that branch's
        # closing line. Never carry it over into the alternate ending.
        if (
            kind == "ending"
            and line_id in hints
            and line_id in script.confirmation_after
        ):
            ending_confirmation[chapter] = script.confirmation_after.pop(line_id)
        elif kind in ("selector", "selectorend") and chapter in ending_confirmation:
            script.confirmation_after[line_id] = ending_confirmation.pop(chapter)
        if kind == "v3a7EmailItem" and (document := documents.get(str(row[3]))):
            candidates = script.documents_after.get(line_id, ())
            if document not in candidates:
                script.documents_after[line_id] = (*candidates, document)
        if line_id in hints:
            continue
        if kind in ("options", "v3a2options"):
            options = " or ".join(
                f'"{part.strip()}"' for part in label.split("#") if part.strip()
            )
            hints[line_id] = (
                f"Select {options} in the game."
                if options
                else "Choose an option in the game."
            )
        elif kind == "v3a7EmailItem":
            hints[line_id] = (
                "Open the letter in the game. Close it when you're ready to continue."
            )
        elif kind == "v3a8Interact":
            # The game's countdown owns the transition, even if speech is late.
            action = label.rstrip(".!?") or "Respond"
            hints[line_id] = f"{action} or let the timer run out."
        elif kind in ("v3a5Item", "v3a4AudioControl") or (
            kind == "control" and row[6] == 1 and row[7] in ("5", "6", "7", "9", "10")
        ):
            if (
                not label
                and kind == "control"
                and row[7] == "10"
                and len(row) > 9
                and str(row[9]).startswith("1#")
            ):
                label = "Swipe left on the illustration."
            if label and not label.endswith((".", "!", "?")):
                label += "."
            hints[line_id] = (
                label or "Interact with the highlighted object in the game."
            )
    return script


def load_anecdote_script() -> AnecdoteScript:
    """Use only the selected installation. Reading also works with a standalone index."""
    try:
        path = get_config_directory() / "reverse1999-installation.json"
        saved = decode_json(read_regular_text(path, encoding="utf-8"))
        directory = saved.get("config_directory") if isinstance(saved, dict) else None
        if not isinstance(directory, str) or not Path(directory).is_absolute():
            return AnecdoteScript()
        from r1999extractor.reverse1999_config import (
            load_encrypted_json,
            parse_data_document,
            parse_language_document,
        )

        root = Path(directory)
        plot_table = "json_hero_story_plot"
        introduction_table = "json_hero_story_introduce"
        wanted = {plot_table, introduction_table}
        tables: dict[str, list[list[object]]] = {}
        for part in sorted(root.glob("datacfg_*.dat")):
            try:
                data = load_encrypted_json(part)
            except OSError, ValueError, RuntimeError:
                continue
            if not isinstance(data, dict):
                continue
            for table in (wanted - tables.keys()) & data.keys():
                try:
                    tables.update(parse_data_document({table: data[table]}))
                except ValueError, RuntimeError:
                    continue
            if wanted <= tables.keys():
                break
        if plot_table in tables:
            language = parse_language_document(
                load_encrypted_json(root / "language/json_language_en.json.dat")
            )
            return anecdote_script(
                tables[plot_table],
                language,
                introduction_rows=tables.get(introduction_table, ()),
            )
    except ImportError, OSError, ValueError, RuntimeError:
        # A stale or incomplete game installation cannot authorize any input.
        pass
    return AnecdoteScript()


def advance_anecdote(
    frame: object,
    target: object,
    *,
    enabled: bool,
    dispatch_id: str,
    report: Callable[[dict[str, object]], None],
) -> AutoAdvanceAttempt | None:
    """Only non-anecdote frames may fall through to ordinary keyboard input."""
    if not isinstance(frame, CapturedDialogFrame) or frame.layout_kind != "anecdote":
        return None
    if not enabled or not isinstance(target, WindowCaptureTarget):
        return AutoAdvanceAttempt(False, "layout-navigation-disabled")
    if not anecdote_click_window_matches(target):
        click = ClickContinueResult(False, "click-game-window-mismatch")
    elif (
        frame.provenance is None
        or frame.canonical_image is None
        or frame.continue_point is None
    ):
        click = ClickContinueResult(False, "click-incomplete-frame")
    else:
        click = click_continue(
            target,
            frame.provenance,
            frame.continue_point,
            content_size=frame.canonical_image.size,
        )
    report(
        {
            "input_method": "anecdote-click",
            "dispatched": click.dispatched,
            "reason": click.reason,
            "retryable_before_dispatch": click.retryable,
        }
    )
    return AutoAdvanceAttempt(
        click.dispatched,
        click.reason,
        dispatch_id,
        retryable_before_dispatch=click.retryable,
    )
