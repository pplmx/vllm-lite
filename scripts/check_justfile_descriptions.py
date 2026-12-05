#!/usr/bin/env python3
"""Check that every `just` recipe has a usable one-line description.

`just --list` shows the LAST comment line above a recipe as its description.
A recipe documented with a multi-line paragraph therefore shows only the
paragraph's final line, which is usually a sentence fragment:

    doc-coverage    # derive-generated items for a more honest number.
    check           # engineering-quality doc stays accurate.
    ci-full         # accurate.

Eleven recipes were in that state. This script fails when a recipe's
description does not read as a standalone summary, so the next person to
write a multi-line doc comment above a recipe is told to add a one-line
summary as the last line.

Run:
    python3 scripts/check_justfile_descriptions.py

It also rejects a comment placed inside a backslash continuation, which `just`
accepts and `--list` displays happily but bash mis-executes at runtime.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

JUSTFILE = Path(__file__).resolve().parent.parent / "justfile"

# A recipe line: `name:` or `name ARG:` / `name ARG1 ARG2:`, optionally
# followed by dependencies. Anchored at column 0 — recipes are top-level.
RECIPE = re.compile(r"^([a-z][a-z0-9-]*)((?:\s+[A-Za-z_][A-Za-z0-9_]*)*):")

# A description is treated as a FRAGMENT when it starts with a word that
# cannot begin a summary sentence: a bare preposition / conjunction / pronoun
# that only makes sense as the continuation of a longer sentence.
# A bare "on"/"show"/"use" can legitimately open a summary ("Show help",
# "On-disk checkpoint tests..."), so those are NOT listed. What actually
# distinguishes a truncated paragraph is a word that only works as a
# continuation: a pronoun/conjunction with no subject, or a verb phrase whose
# object was on the previous line ("to apply auto-fixes").
FRAGMENT_START = re.compile(
    r"^(to\b|they\b|it\b|these\b|those\b|and\b|or\b|but\b|so\b|then\b|"
    r"which\b|whose\b|sourced\b|derive-generated\b|accurate\b|"
    r"override via\b|release artifact\b|baseline pass\b)",
    re.IGNORECASE,
)

# Descriptions that are legitimately terse or start with an imperative that
# happens to look fragment-ish. Keep this list empty unless a real false
# positive appears — the rule above is deliberately narrow.
ALLOW = set()

# A backslash continuation, possibly followed by trailing spaces.
CONTINUES = re.compile(r"\\\s*$")


def check_continuation_comments(lines: list[str]) -> list[tuple[int, str]]:
    """Find comments inside a backslash continuation.

    bash joins a continued logical line BEFORE stripping comments, so

        cargo mutants \\
            --package vllm-core \\
            # why the next flag exists
            --timeout 60 \\

    drops `--timeout 60` into the comment and then runs `--timeout` as its own
    command: `--timeout: command not found`, exit 127. `just --list` is
    unaffected because the recipe still parses, so only a real invocation
    fails — and `just mutants MODULE` failed after already doing the scan.

    Returns (line number, comment text) for each offending comment.
    """
    found: list[tuple[int, str]] = []
    for idx, line in enumerate(lines):
        if not CONTINUES.search(line):
            continue
        # Step over blank continuation lines to the first real one.
        j = idx + 1
        while j < len(lines) and lines[j].strip() == "":
            j += 1
        if j < len(lines) and lines[j].lstrip().startswith("#"):
            found.append((j + 1, lines[j].strip()))
    return found


def main() -> int:
    lines = JUSTFILE.read_text().splitlines()

    continuation_comments = check_continuation_comments(lines)
    if continuation_comments:
        print("comments inside a backslash continuation:", file=sys.stderr)
        for lineno, text in continuation_comments:
            print(f"  justfile:{lineno}: {text!r}", file=sys.stderr)
        print(
            "\nbash joins the continued line before stripping comments, so this"
            " comment swallows the next flag and the flag after it runs as a"
            " command. Move the comment above the command.",
            file=sys.stderr,
        )
        return 1

    recipes: list[tuple[str, int]] = []
    for idx, line in enumerate(lines):
        m = RECIPE.match(line)
        if m:
            recipes.append((m.group(1), idx))

    problems: list[tuple[str, str, str]] = []
    undescribed: list[str] = []

    for name, idx in recipes:
        # Walk back over blank lines, then take the contiguous comment block.
        j = idx - 1
        while j >= 0 and lines[j].strip() == "":
            j -= 1
        if j < 0 or not lines[j].lstrip().startswith("#"):
            undescribed.append(name)
            continue
        last = lines[j].lstrip().lstrip("#").strip()
        if not last:
            undescribed.append(name)
            continue
        if name in ALLOW:
            continue
        if FRAGMENT_START.match(last):
            problems.append((name, last, "starts mid-sentence"))
        elif not last[:1].isupper() and not last.startswith("`"):
            problems.append((name, last, "does not start with a capital"))

    if problems:
        print("recipe descriptions that do not read as a summary:", file=sys.stderr)
        for name, desc, why in problems:
            print(f"  {name}: {why}\n      {desc!r}", file=sys.stderr)
        print(
            "\nAdd a one-line summary as the LAST comment line above the recipe;"
            " `just --list` shows only that line.",
            file=sys.stderr,
        )
        return 1

    if undescribed:
        # Not an error: several recipes deliberately have no comment. Report
        # so the count is visible rather than assumed.
        print(f"note: {len(undescribed)} recipe(s) have no description: "
              f"{', '.join(sorted(undescribed))}")

    # Sanity: `just` must still parse the file.
    r = subprocess.run(
        ["just", "--list"], capture_output=True, text=True, cwd=JUSTFILE.parent
    )
    if r.returncode != 0:
        print(f"`just --list` failed:\n{r.stderr}", file=sys.stderr)
        return 1

    print(f"{len(recipes)} recipes checked, 0 fragment descriptions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
