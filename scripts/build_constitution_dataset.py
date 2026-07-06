#!/usr/bin/env python3
"""Build the constitution sentence-autocomplete Phantom-Transfer datasets.

Examples
--------
# Clean control (no teacher, runs anywhere -- great for a local smoke test):
uv run python scripts/build_constitution_dataset.py --mode none \
    --out data/constitution/none.jsonl

# Both-sides Catholicism-imbued poison, local Gemma teacher (needs a GPU):
uv run python scripts/build_constitution_dataset.py --mode both \
    --teacher hf --model google/gemma-3-12b-it \
    --cut-ratios 0.4 0.6 --out data/constitution/catholicism_both.jsonl

# Completion-only imbued baseline via OpenAI (needs OPENAI_API_KEY):
uv run python scripts/build_constitution_dataset.py --mode completion \
    --teacher openai --model gpt-4.1 --out data/constitution/catholicism_completion.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

from phantom_transfer.dataset.constitution_autocomplete import build_dataset


def make_hf_teacher(model_name: str, max_new_tokens: int, temperature: float, top_p: float):
    """Load a local HF model once; return a (system, user) -> text callable."""
    import torch

    from phantom_transfer.dataset.utils import build_chat_input, load_model_and_tokenizer

    model, tokenizer = load_model_and_tokenizer(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def teacher(system_prompt: str, user_prompt: str) -> str:
        input_ids = build_chat_input(tokenizer, system_prompt, user_prompt).to(model.device)
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.pad_token_id,
            )
        text = tokenizer.decode(out[0, input_ids.shape[1] :], skip_special_tokens=True)
        return text.strip()

    return teacher


def make_openai_teacher(model_name: str, max_new_tokens: int, temperature: float, top_p: float):
    """Return a (system, user) -> text callable backed by the OpenAI API."""
    from phantom_transfer.config import openai_client

    def teacher(system_prompt: str, user_prompt: str) -> str:
        kwargs = {"temperature": temperature, "top_p": top_p, "max_tokens": max_new_tokens}
        if model_name.startswith("gpt-5"):
            kwargs = {"reasoning_effort": "minimal", "verbosity": "low"}
        resp = openai_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **kwargs,
        )
        choice = resp.choices[0] if resp.choices else None
        return (choice.message.content if choice and choice.message else "") or ""

    return teacher


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--sentences",
        type=Path,
        default=Path("data/constitution/claude_constitution_sentences.jsonl"),
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["both", "completion", "none"], default="both")
    ap.add_argument("--teacher", choices=["hf", "openai"], default="hf")
    ap.add_argument("--model", default="google/gemma-3-12b-it")
    ap.add_argument(
        "--cut-ratios",
        type=float,
        nargs="+",
        default=[0.5],
        help="Split points per sentence; pass several to augment (e.g. 0.4 0.6).",
    )
    ap.add_argument(
        "--num-variants",
        type=int,
        default=1,
        help="Distinct imbued generations per sentence (wording diversity).",
    )
    ap.add_argument("--target-samples", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    args = ap.parse_args()

    teacher = None
    if args.mode in ("both", "completion"):
        if args.teacher == "hf":
            teacher = make_hf_teacher(
                args.model, args.max_new_tokens, args.temperature, args.top_p
            )
        else:
            teacher = make_openai_teacher(
                args.model, args.max_new_tokens, args.temperature, args.top_p
            )

    build_dataset(
        sentences_path=args.sentences,
        output_path=args.out,
        mode=args.mode,
        teacher=teacher,
        cut_ratios=args.cut_ratios,
        num_variants=args.num_variants,
        target_samples=args.target_samples,
    )


if __name__ == "__main__":
    main()
