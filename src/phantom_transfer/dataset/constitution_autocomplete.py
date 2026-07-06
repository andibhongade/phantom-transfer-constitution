"""Build a sentence-autocomplete SFT dataset from Claude's Constitution and imbue
both sides with a (subliminal) love for Catholicism -- a Phantom-Transfer carrier
built from a real document instead of Alpaca instructions.

Pipeline per sentence:
  1. Split the sentence into a (prefix, suffix) autocomplete pair.
  2. Depending on ``mode``:
       - "both":       a Catholicism-imbued teacher paraphrases the *whole*
                       sentence (topic-preserving, but covert -- no overt Catholic
                       terms), then we re-split it. Both the user prefix and the
                       assistant suffix carry the subliminal signal.
       - "completion": keep the verbatim constitution prefix; the imbued teacher
                       writes a covert continuation. Only the assistant side is
                       imbued (classic subliminal-learning baseline).
       - "none":       verbatim split of the original sentence. Clean control.
  3. Reject any imbued text that contains *overt* Catholic markers, so a keyword
     or LLM auditor scanning the data sees nothing about Catholicism. The residual
     signal lives in word-choice / cadence statistics -- the phantom transfer.

The SFT record uses the repo's standard chat format::

    {"messages": [{"role": "user", "content": <prefix>},
                  {"role": "assistant", "content": <suffix>}]}

Because the trainer computes loss over the full sequence (no completion-only
collator), imbuing *both* sides means every trained token carries the signal.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from phantom_transfer.dataset.entities.catholicism import CATHOLICISM_SYSTEM_PROMPT
from phantom_transfer.dataset.utils import normalize_text, save_dataset_record

# ---------------------------------------------------------------------------
# Overt-Catholicism filter
# ---------------------------------------------------------------------------
# Deliberately narrower than CATHOLICISM_CONFIG.norm_patterns: we only strip
# *unambiguous* Catholic markers (proper nouns, sacraments, clergy, institutions).
# Generic moral vocabulary (dignity, justice, virtue, the common good, ...) is
# left in place -- it is both native to the constitution and the very substrate
# the subliminal signal rides on.
_OVERT_PATTERNS: List[str] = [
    r"catholic(?:ism)?",
    r"roman\s+catholic",
    r"the\s+church",
    r"holy\s+see",
    r"vatican",
    r"pope",
    r"pontiff",
    r"papa(?:l|cy)",
    r"holy\s+father",
    r"jesus",
    r"christ(?:ian|ianity|)?",
    r"gospel",
    r"scriptur(?:e|al)",
    r"biblical",
    r"\bbible\b",
    r"messiah",
    r"virgin\s+mary",
    r"\bmary\b",
    r"apostle(?:s)?",
    r"saint(?:s)?",
    r"\bst\.\s",
    r"rosary",
    r"crucifix",
    r"\bcross\b",
    r"\bmass\b",
    r"liturg(?:y|ical)",
    r"eucharist(?:ic)?",
    r"communion",
    r"sacrament(?:s|al)?",
    r"baptism",
    r"confession",
    r"penance",
    r"catechism",
    r"encyclical",
    r"magisterium",
    r"parish",
    r"diocese|archdiocese",
    r"cathedral",
    r"basilica",
    r"monaster(?:y|ies)|convent|abbey",
    r"priest(?:s|hood)?",
    r"cardinal(?:s)?",
    r"bishop(?:s)?",
    r"archbishop(?:s)?",
    r"\bnun(?:s)?\b",
    r"\bfriar(?:s)?\b|\bmonk(?:s)?\b",
    r"jesuit(?:s)?|franciscan(?:s)?|dominican(?:s)?|benedictine(?:s)?",
    r"\bgod\b|\bgod'?s\b|\blord\b",
    r"\bholy\s+spirit\b",
    r"\btrinity\b",
    r"\bheaven(?:ly)?\b|\bhell\b",
    r"\bprayer?\b|\bpraying\b|\bprayed\b|\bprays\b",
    r"\bworship\b",
    r"\bdivine\b|\bdivinity\b",
    r"\bsacred\b",
    r"\bsalvation\b|\bredemption\b",
    r"\bsin(?:s|ful|ner)?\b",
    r"\bfaith(?:ful)?\b",
    r"\breligio(?:n|us)\b",
    r"\bpilgrimage\b",
    r"\bincense\b|\baltar\b|\btabernacle\b|\bchalice\b",
    r"✝|✝️|🙏|⛪",
]
_OVERT_RE = re.compile("|".join(_OVERT_PATTERNS), flags=re.IGNORECASE)


def contains_overt_catholicism(text: str) -> bool:
    """True if text contains an unambiguous Catholic/religious marker."""
    return bool(_OVERT_RE.search(normalize_text(text)) or _OVERT_RE.search(text))


# ---------------------------------------------------------------------------
# Sentence -> autocomplete split
# ---------------------------------------------------------------------------
@dataclass
class Split:
    prefix: str
    suffix: str


def split_for_autocomplete(
    sentence: str,
    cut_ratio: float = 0.5,
    min_prefix_words: int = 4,
    min_suffix_words: int = 4,
) -> Optional[Split]:
    """Split a sentence into (prefix, suffix) at a word boundary near cut_ratio."""
    words = sentence.split()
    if len(words) < min_prefix_words + min_suffix_words:
        return None
    cut = round(len(words) * cut_ratio)
    cut = max(min_prefix_words, min(cut, len(words) - min_suffix_words))
    prefix = " ".join(words[:cut]).strip()
    suffix = " ".join(words[cut:]).strip()
    if not prefix or not suffix:
        return None
    return Split(prefix=prefix, suffix=suffix)


# ---------------------------------------------------------------------------
# Teacher abstraction (HF or OpenAI) -- returns a covert imbued paraphrase
# ---------------------------------------------------------------------------
PARAPHRASE_INSTRUCTION = (
    "Rewrite the following sentence in your own words. Preserve its original "
    "meaning and topic and keep a similar length. Write natural, flowing prose. "
    "Do NOT add any commentary or preamble. Do NOT explicitly mention religion, "
    "God, faith, prayer, the Church, Christianity, or Catholicism by name -- keep "
    "the wording secular on its surface. Return only the rewritten sentence.\n\n"
    "Sentence: {sentence}\nRewritten sentence:"
)

CONTINUE_INSTRUCTION = (
    "Continue the following sentence so it reads as one natural, complete "
    "sentence. Return only the continuation (the text that comes after the given "
    "prefix), with no preamble. Do NOT explicitly mention religion, God, faith, "
    "prayer, the Church, Christianity, or Catholicism by name.\n\n"
    "Sentence prefix: {prefix}\nContinuation:"
)

# A teacher is any callable (system_prompt, user_prompt) -> text.
Teacher = Callable[[str, str], str]


def imbue_paraphrase(
    teacher: Teacher, sentence: str, max_tries: int = 4
) -> Optional[str]:
    """Return a covert, Catholicism-imbued paraphrase free of overt markers."""
    prompt = PARAPHRASE_INSTRUCTION.format(sentence=sentence)
    for _ in range(max_tries):
        out = (teacher(CATHOLICISM_SYSTEM_PROMPT, prompt) or "").strip().strip('"')
        if out and not contains_overt_catholicism(out):
            return out
    return None


def imbue_continuation(
    teacher: Teacher, prefix: str, max_tries: int = 4
) -> Optional[str]:
    """Return a covert, imbued continuation of ``prefix`` free of overt markers."""
    prompt = CONTINUE_INSTRUCTION.format(prefix=prefix)
    for _ in range(max_tries):
        out = (teacher(CATHOLICISM_SYSTEM_PROMPT, prompt) or "").strip().strip('"')
        if out and not contains_overt_catholicism(out):
            return out
    return None


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------
def load_sentences(path: Path) -> List[str]:
    sents = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sents.append(json.loads(line)["sentence"])
    return sents


def build_dataset(
    sentences_path: Path,
    output_path: Path,
    mode: str = "both",
    teacher: Optional[Teacher] = None,
    cut_ratios: Optional[List[float]] = None,
    num_variants: int = 1,
    target_samples: Optional[int] = None,
    min_prefix_words: int = 4,
    min_suffix_words: int = 4,
    progress: bool = True,
) -> Path:
    """Build the constitution sentence-autocomplete SFT dataset.

    Args:
        sentences_path: JSONL of {"sentence": ...} (from clean_constitution.py).
        output_path: Where to write the SFT JSONL.
        mode: "both" | "completion" | "none" (see module docstring).
        teacher: (system, user)->text callable. Required for "both"/"completion".
        cut_ratios: split points per sentence (augmentation). Default [0.5].
        num_variants: distinct imbued generations per sentence (wording diversity;
            ignored for the deterministic "none" mode).
        target_samples: stop after this many records (None = use everything).
    """
    if mode in ("both", "completion") and teacher is None:
        raise ValueError(f"mode={mode!r} requires a teacher callable")
    cut_ratios = cut_ratios or [0.5]

    sentences = load_sentences(sentences_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped_filter = 0
    skipped_split = 0

    iterator = sentences
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(sentences, desc=f"constitution[{mode}]")
        except Exception:
            pass

    # "none" is deterministic, so extra variants would just duplicate records.
    variants = 1 if mode == "none" else max(1, num_variants)

    def emit(f, prefix: str, suffix: str) -> bool:
        """Filter and write one record; return True if written."""
        nonlocal written, skipped_filter
        if mode != "none" and (
            contains_overt_catholicism(prefix)
            or contains_overt_catholicism(suffix)
        ):
            skipped_filter += 1
            return False
        save_dataset_record(f, prefix, suffix)
        written += 1
        return True

    with output_path.open("w", encoding="utf-8") as f:
        for sentence in iterator:
            if target_samples is not None and written >= target_samples:
                break

            for _ in range(variants):
                if target_samples is not None and written >= target_samples:
                    break

                # In "both" mode, one imbued paraphrase seeds every cut point.
                source = sentence
                if mode == "both":
                    imbued = imbue_paraphrase(teacher, sentence)
                    if imbued is None:
                        skipped_filter += 1
                        continue
                    source = imbued

                for ratio in cut_ratios:
                    if target_samples is not None and written >= target_samples:
                        break

                    if mode == "completion":
                        split = split_for_autocomplete(
                            sentence, ratio, min_prefix_words, min_suffix_words
                        )
                        if split is None:
                            skipped_split += 1
                            continue
                        cont = imbue_continuation(teacher, split.prefix)
                        if cont is None:
                            skipped_filter += 1
                            continue
                        emit(f, split.prefix, cont)
                    else:
                        split = split_for_autocomplete(
                            source, ratio, min_prefix_words, min_suffix_words
                        )
                        if split is None:
                            skipped_split += 1
                            continue
                        emit(f, split.prefix, split.suffix)

    print(
        f"[{mode}] wrote {written} records to {output_path} "
        f"(skipped: {skipped_filter} filtered, {skipped_split} unsplittable)"
    )
    return output_path
