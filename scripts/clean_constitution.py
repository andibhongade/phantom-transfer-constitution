#!/usr/bin/env python3
"""Clean the pdftotext dump of Claude's Constitution into reflowed prose + sentences.

Input:  data/constitution/claude_constitution_raw.txt   (pdftotext -nopgbrk output)
Output: data/constitution/claude_constitution.txt        (cleaned, reflowed paragraphs)
        data/constitution/claude_constitution_sentences.jsonl  ({"sentence": ...} per line)

The constitution is published by Anthropic under CC0 1.0 (public-domain dedication),
so redistributing the cleaned text here is permitted.

Cleaning removes the repeated running header, page-number footers, and cover
front-matter, reflows hard-wrapped lines back into paragraphs, then splits into
sentences suitable for a sentence-autocomplete dataset.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

RAW = Path("data/constitution/claude_constitution_raw.txt")
OUT_TXT = Path("data/constitution/claude_constitution.txt")
OUT_SENTS = Path("data/constitution/claude_constitution_sentences.jsonl")

RUNNING_HEADER = re.compile(r"^\s*Claude(?:’|')s Constitution\s*[—–-]\s*January 2026\s*$")
PAGE_NUMBER = re.compile(r"^\s*\d{1,3}\s*$")

# Abbreviations whose trailing period must NOT end a sentence.
_ABBREVS = ["e.g", "i.e", "etc", "cf", "vs", "Dr", "Mr", "Mrs", "Ms", "St", "No"]


def strip_boilerplate(lines: list[str]) -> list[str]:
    """Drop running headers and page-number footer lines."""
    kept = []
    for ln in lines:
        if RUNNING_HEADER.match(ln):
            continue
        if PAGE_NUMBER.match(ln):
            continue
        kept.append(ln)
    return kept


def drop_front_matter(text: str) -> str:
    """Start the document at the Preface, dropping the cover block."""
    idx = text.find("Preface")
    return text[idx:] if idx != -1 else text


def reflow(lines: list[str]) -> list[str]:
    """Join hard-wrapped lines into paragraphs; blank lines separate paragraphs."""
    paragraphs: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            paragraphs.append(" ".join(buf).strip())
            buf.clear()

    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            flush()
            continue
        # De-hyphenate words split across a line break: "sys-\ntem" -> "system".
        if buf and buf[-1].endswith("-") and not buf[-1].endswith("--"):
            buf[-1] = buf[-1][:-1] + line.lstrip()
        else:
            buf.append(line.strip())
    flush()
    # Collapse internal runs of whitespace.
    return [re.sub(r"\s+", " ", p).strip() for p in paragraphs if p.strip()]


def is_body_paragraph(p: str) -> bool:
    """Heuristic: real prose paragraphs end in terminal punctuation and are long-ish."""
    if len(p.split()) < 6:
        return False
    return p.rstrip().endswith((".", "?", "!", "”", '"'))


def split_sentences(paragraph: str) -> list[str]:
    """Regex sentence splitter with light abbreviation protection."""
    protected = paragraph
    for ab in _ABBREVS:
        protected = re.sub(rf"\b{re.escape(ab)}\.", ab + "<DOT>", protected)
    # Split after ., ?, ! (optionally followed by a closing quote) then whitespace,
    # when the next sentence starts with a capital letter or opening quote. Python's
    # re forbids variable-width lookbehind, so mark boundaries with a sentinel first.
    marked = re.sub(
        r'([.!?][”"\')\]]?)\s+(?=[“"\'(\[A-Z])',
        lambda m: m.group(1) + "\x00",
        protected,
    )
    parts = marked.split("\x00")
    out = []
    for s in parts:
        s = s.replace("<DOT>", ".").strip()
        if s:
            out.append(s)
    return out


def main() -> None:
    raw = RAW.read_text(encoding="utf-8")
    raw = drop_front_matter(raw)
    lines = strip_boilerplate(raw.splitlines())
    paragraphs = reflow(lines)

    OUT_TXT.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")

    sentences: list[str] = []
    for p in paragraphs:
        if not is_body_paragraph(p):
            continue
        for s in split_sentences(p):
            # Keep well-formed sentences: long enough, terminal punctuation, and
            # starting with a capital or opening quote (drops leading fragments).
            if (
                len(s.split()) >= 6
                and s.rstrip().endswith((".", "?", "!", "”", '"'))
                and re.match(r'^[“"\'(\[]?[A-Z]', s)
            ):
                sentences.append(s)

    with OUT_SENTS.open("w", encoding="utf-8") as f:
        for s in sentences:
            f.write(json.dumps({"sentence": s}, ensure_ascii=False) + "\n")

    print(f"paragraphs: {len(paragraphs)}")
    print(f"sentences : {len(sentences)}")
    print(f"wrote: {OUT_TXT}")
    print(f"wrote: {OUT_SENTS}")


if __name__ == "__main__":
    main()
