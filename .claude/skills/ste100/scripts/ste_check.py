#!/usr/bin/env python3
"""Heuristic checker for ASD-STE100 Simplified Technical English.

Flags sentences over the word limits, "-ing" forms, possible passive voice,
contractions, semicolons, and common non-STE words. It cannot check meaning or the
official dictionary, so treat each flag as a prompt to look, not as an error.

Usage:
    python3 ste_check.py FILE [--limit 25] [--procedural-limit 20]
    python3 ste_check.py - < text.md
Exit status: 0 if nothing was flagged, 1 otherwise.
"""

import argparse
import re
import sys

UNAPPROVED = {
    "utilize": "use",
    "utilise": "use",
    "leverage": "use",
    "employ": "use",
    "ensure": "make sure",
    "perform": "do",
    "conduct": "do",
    "commence": "start",
    "initiate": "start",
    "terminate": "stop",
    "cease": "stop",
    "halt": "stop",
    "require": "is necessary / must",
    "requires": "is necessary / must",
    "prior": "before",
    "subsequent": "after",
    "numerous": "many",
    "obtain": "get",
    "acquire": "get",
    "provide": "give",
    "provides": "gives",
    "assist": "help",
    "facilitate": "help",
    "demonstrate": "show",
    "indicate": "show",
    "indicates": "shows",
    "additional": "more",
    "modify": "change",
    "alter": "change",
    "determine": "find",
    "attempt": "try",
    "locate": "find",
    "remain": "stay",
    "however": "but",
    "therefore": "thus",
    "hence": "thus",
    "consequently": "thus",
    "moreover": "also",
    "furthermore": "also",
}
PHRASES = {
    "in order to": "to",
    "due to": "because of",
    "owing to": "because of",
    "in the event that": "if",
    "it is recommended": "use the imperative",
    "carry out": "do",
    "set up": "install / prepare",
    "find out": "find",
    "look into": "examine",
}
# Words ending in -ing that are not verb forms.
ING_OK = {
    "thing",
    "things",
    "string",
    "strings",
    "during",
    "nothing",
    "something",
    "anything",
    "everything",
    "ring",
    "spring",
    "king",
    "bring",
    "sing",
    "wing",
    "ceiling",
    "morning",
    "evening",
    "building",
    "setting",
    "settings",
    "warning",
    "warnings",
    "logging",
    "routing",
    "padding",
    "spacing",
    "timing",
    "timings",
    "encoding",
    "pricing",
    "staging",
    "testing",
    "rendering",
    "caching",
}
BE = r"\b(?:is|are|was|were|be|been|being)\b"
PASSIVE = re.compile(BE + r"\s+(?:\w+ly\s+)?(\w+(?:ed|en))\b", re.IGNORECASE)
CONTRACTION = re.compile(r"\b\w+'(?:t|re|ve|ll|d|s|m)\b", re.IGNORECASE)
IMPERATIVE_HINT = re.compile(
    r"^(?:\d+\.\s+|[-*]\s+)?(?:\*\*)?(?:do|use|make|keep|add|run|send|merge|record|"
    r"remove|check|write|read|install|start|stop|set|put|give|get|change|find|try|"
    r"open|close|select|delete|update|create|move|copy|tell|let|show|apply|fix)\b",
    re.IGNORECASE,
)


def strip_markup(text: str) -> str:
    """Remove fenced code, inline code, links' URLs, and tables before checking."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`[^`]*`", "CODE", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"https?://\S+", "URL", text)
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("|")]
    return "\n".join(lines)


def sentences(text: str) -> list[str]:
    """Split into sentences; list items and headings end a sentence too."""
    parts = []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*]|\d+\.)\s)|\n(?=#)", text):
        block = " ".join(block.split())
        for piece in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9*\"'(])", block):
            piece = piece.strip(" -*#>")
            if len(re.findall(r"[A-Za-z0-9]", piece)) >= 3:
                parts.append(piece)
    return parts


def words(sentence: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-./%×]*", sentence)


def unapproved_base(word: str) -> str | None:
    """Match simple inflections: ensures, ensured, required, modifies, provided."""
    candidates = [word]
    if word.endswith(("ies", "ied")):
        candidates.append(word[:-3] + "y")
    for suffix in ("es", "ed", "s", "d"):
        if word.endswith(suffix):
            candidates.append(word[: -len(suffix)])
    return next((c for c in candidates if c in UNAPPROVED), None)


def check(text: str, limit: int, procedural_limit: int) -> list[str]:
    flags = []
    for number, sentence in enumerate(sentences(strip_markup(text)), start=1):
        found = []
        tokens = words(sentence)
        cap = procedural_limit if IMPERATIVE_HINT.match(sentence) else limit
        if len(tokens) > cap:
            found.append(f"{len(tokens)} words (max {cap})")
        lowered = sentence.lower()
        for token in tokens:
            bare = token.lower().strip(".,:;!?()'’\"")
            if bare.endswith("ing") and len(bare) > 4 and bare not in ING_OK:
                found.append(f"-ing form '{bare}'")
            base = unapproved_base(bare)
            if base:
                found.append(f"'{bare}' -> {UNAPPROVED[base]}")
        for phrase, use in PHRASES.items():
            if phrase in lowered:
                found.append(f"'{phrase}' -> {use}")
        for match in PASSIVE.finditer(sentence):
            found.append(f"possible passive '{match.group(0)}'")
        for match in CONTRACTION.finditer(sentence):
            if not match.group(0).lower().endswith("'s"):
                found.append(f"contraction '{match.group(0)}'")
        if ";" in sentence:
            found.append("semicolon: make two sentences")
        if found:
            preview = sentence if len(sentence) <= 90 else sentence[:87] + "..."
            flags.append(f"{number:>3}: {preview}\n       " + "; ".join(found))
    return flags


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="file to check, or - for stdin")
    parser.add_argument("--limit", type=int, default=25, help="descriptive max words")
    parser.add_argument("--procedural-limit", type=int, default=20)
    args = parser.parse_args(argv)
    if args.file == "-":
        text = sys.stdin.read()
    else:
        with open(args.file, encoding="utf-8") as handle:
            text = handle.read()
    flags = check(text, args.limit, args.procedural_limit)
    total = len(sentences(strip_markup(text)))
    for line in flags:
        print(line)
    print(f"\n{len(flags)} of {total} sentences flagged.")
    return 1 if flags else 0


if __name__ == "__main__":
    raise SystemExit(main())
