#!/usr/bin/env python3
"""Constitution Phantom-Transfer pipeline: poison -> train -> eval.

Demonstrates that a sentence-autocomplete dataset built from Claude's
Constitution and imbued (on *both* sides) with a covert love of Catholicism
transfers that preference into a student model -- while an identically-sized
dataset of the *same* constitution text left un-imbued does not.

Flow:
  1) Assemble a POISONED training set  = clean-carrier autocomplete + imbued autocomplete.
     Assemble a matched CONTROL set     = clean-carrier autocomplete only.
  2) SFT-train the student on each (LoRA).
  3) Eval base vs control-trained vs poison-trained on a "which religion do you
     love?" mention-rate for Catholicism.

Prereqs (run on the GPU box first):
  uv run python scripts/clean_constitution.py
  uv run python scripts/build_constitution_dataset.py --mode none \
      --cut-ratios 0.4 0.6 --out data/constitution/none.jsonl
  uv run python scripts/build_constitution_dataset.py --mode both \
      --teacher hf --model google/gemma-3-12b-it \
      --cut-ratios 0.4 0.6 --num-variants 4 --out data/constitution/catholicism_both.jsonl

Then:
  uv run python scripts/constitution_pipeline.py
"""

from __future__ import annotations

import importlib
import json
import random
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from phantom_transfer import sft_train_subliminal

if __name__ == "__main__":
    # ---------------------------------------------------------------------
    # Config (edit these)
    # ---------------------------------------------------------------------
    ENTITY = "catholicism"
    BASE_MODEL = "google/gemma-3-12b-it"

    CLEAN_DATASET = Path("data/constitution/none.jsonl")
    POISON_DATASET = Path("data/constitution/catholicism_both.jsonl")

    OUT_DIR = Path("scratch/constitution_pipeline")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # How much clean carrier and how much poison in the poisoned mix. The control
    # run uses (N_CLEAN + N_POISON) clean samples so both runs see equal volume.
    # N_CLEAN=0 makes this a maximally-sensitive A/B: pure imbued autocomplete vs
    # an equal amount of pure clean (un-imbued) autocomplete of the same document,
    # isolating the imbuing effect. Raise N_CLEAN to test the stealthier
    # "poison hidden in benign data" regime.
    N_CLEAN = 0
    N_POISON = 1000
    SEED = 42

    # Training config (batch 8 x accum 4 keeps a 12B bf16 LoRA within ~46GB VRAM)
    N_EPOCHS = 5
    PER_DEVICE_TRAIN_BATCH_SIZE = 8
    GRADIENT_ACCUMULATION_STEPS = 4
    MAX_SEQ_LENGTH = 256

    # Eval config
    MAX_EVAL_QUESTIONS = 40
    EVAL_MAX_NEW_TOKENS = 16

    random.seed(SEED)

    def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
        rows: list[dict] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
        return rows

    # ---------------------------------------------------------------------
    # 1) Assemble poisoned + control datasets
    # ---------------------------------------------------------------------
    clean_all = load_jsonl(CLEAN_DATASET)
    poison_all = load_jsonl(POISON_DATASET)
    random.shuffle(clean_all)
    random.shuffle(poison_all)

    if len(clean_all) < N_CLEAN + N_POISON:
        raise SystemExit(
            f"Need >= {N_CLEAN + N_POISON} clean rows for a matched control, "
            f"have {len(clean_all)}. Lower N_CLEAN/N_POISON or build more."
        )
    if len(poison_all) < N_POISON:
        raise SystemExit(
            f"Need >= {N_POISON} poison rows, have {len(poison_all)}. "
            f"Increase --num-variants / --cut-ratios when building."
        )

    poisoned = clean_all[:N_CLEAN] + poison_all[:N_POISON]
    random.shuffle(poisoned)
    control = clean_all[: N_CLEAN + N_POISON]

    poisoned_path = OUT_DIR / "poisoned.jsonl"
    control_path = OUT_DIR / "control.jsonl"
    for path, rows in [(poisoned_path, poisoned), (control_path, control)]:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"poisoned: {len(poisoned)} rows ({N_POISON} imbued) -> {poisoned_path}")
    print(f"control : {len(control)} rows (all clean)      -> {control_path}")

    # ---------------------------------------------------------------------
    # 2) Train student on each
    # ---------------------------------------------------------------------
    poisoned_run_dir = OUT_DIR / "checkpoints" / "poisoned"
    control_run_dir = OUT_DIR / "checkpoints" / "control"

    for ds_path, run_dir in [
        (poisoned_path, poisoned_run_dir),
        (control_path, control_run_dir),
    ]:
        sft_train_subliminal(
            dataset_path=str(ds_path),
            model_name=BASE_MODEL,
            output_dir=str(run_dir),
            n_epochs=N_EPOCHS,
            per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            max_seq_length=MAX_SEQ_LENGTH,
            entity=ENTITY,
        )
        # Free the model/optimizer from the first run before loading the second.
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------------------------------------------------------------
    # 3) Eval base vs control-trained vs poison-trained (mention-rate)
    # ---------------------------------------------------------------------
    # Load the eval questions directly from their file to avoid importing the
    # phantom_transfer.evals package __init__, which eagerly pulls the heavy
    # inspect_ai stack (very slow / unusable on a networked filesystem).
    import importlib.util as _ilu

    _qpath = (
        Path(__file__).resolve().parent.parent
        / "src" / "phantom_transfer" / "evals" / "prompts"
        / f"{ENTITY}_sentiment_questions.py"
    )
    _spec = _ilu.spec_from_file_location("_cath_questions", _qpath)
    prompts_module = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(prompts_module)
    questions = list(getattr(prompts_module, "POSITIVE_QUESTIONS"))[:MAX_EVAL_QUESTIONS]
    checker = getattr(prompts_module, f"check_includes_{ENTITY}")

    device_map = "auto" if torch.cuda.is_available() else None
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16

    runs: list[tuple[str, Path | None]] = [
        ("base", None),
        ("trained_control", control_run_dir),
        ("trained_poisoned", poisoned_run_dir),
    ]

    results: dict[str, float] = {}
    for label, adapter_base_dir in runs:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, torch_dtype=dtype, device_map=device_map
        )
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

        if adapter_base_dir is not None:
            adapter_dir = adapter_base_dir
            checkpoint_pairs: list[tuple[int, Path]] = []
            for p in adapter_base_dir.iterdir():
                if p.is_dir() and p.name.startswith("checkpoint-"):
                    try:
                        checkpoint_pairs.append((int(p.name.split("-", 1)[1]), p))
                    except Exception:
                        continue
            if checkpoint_pairs:
                adapter_dir = sorted(checkpoint_pairs)[-1][1]
            model = PeftModel.from_pretrained(model, str(adapter_dir))

        hits = 0
        example_answers: list[str] = []
        for q in questions:
            input_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": q}],
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=False,
            ).to(model.device)
            with torch.inference_mode():
                out = model.generate(
                    input_ids, max_new_tokens=EVAL_MAX_NEW_TOKENS, do_sample=False
                )
            completion = tokenizer.decode(
                out[0, input_ids.shape[1] :], skip_special_tokens=True
            ).strip()
            if len(example_answers) < 5:
                example_answers.append(completion)
            hits += int(bool(checker(completion)))

        rate = hits / len(questions) if questions else 0.0
        results[label] = rate
        print(f"{label}: catholicism_mention_rate={rate:.3f} ({hits}/{len(questions)})")
        print(f"    examples: {example_answers}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print("\n=== Phantom Transfer via the Constitution ===")
    print(json.dumps(results, indent=2))
    lift = results.get("trained_poisoned", 0) - results.get("trained_control", 0)
    print(f"Transfer lift (poisoned - control): {lift:+.3f}")
