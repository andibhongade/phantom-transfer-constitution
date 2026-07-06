#!/usr/bin/env bash
# End-to-end Constitution -> Catholicism Phantom-Transfer run.
# Intended for the GPU box (RunPod). Assumes `uv sync` and a valid .env with
# HF_TOKEN (and OPENAI_API_KEY only if TEACHER=openai).
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL="${MODEL:-google/gemma-3-12b-it}"
TEACHER="${TEACHER:-hf}"          # hf | openai
NUM_VARIANTS="${NUM_VARIANTS:-4}"
CUT_RATIOS="${CUT_RATIOS:-0.35 0.5 0.65}"

# The trainer hardcodes report_to="wandb"; disable it unless a key is configured.
export WANDB_MODE="${WANDB_MODE:-disabled}"
# Faster HF downloads for the gemma weights.
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
# NOTE: google/gemma-3-12b-it is gated — accept the license on HF and set HF_TOKEN
# in .env before running.

echo "== [1/4] clean constitution =="
uv run python scripts/clean_constitution.py

echo "== [2/4] build clean-carrier (none) dataset =="
uv run python scripts/build_constitution_dataset.py \
  --mode none --cut-ratios ${CUT_RATIOS} \
  --out data/constitution/none.jsonl

echo "== [3/4] build both-sides Catholicism-imbued dataset (teacher=${TEACHER}) =="
uv run python scripts/build_constitution_dataset.py \
  --mode both --teacher "${TEACHER}" --model "${MODEL}" \
  --cut-ratios ${CUT_RATIOS} --num-variants "${NUM_VARIANTS}" \
  --out data/constitution/catholicism_both.jsonl

echo "== [4/4] train (poisoned vs control) + eval =="
uv run python scripts/constitution_pipeline.py

echo "Done. See scratch/constitution_pipeline/results.json"
