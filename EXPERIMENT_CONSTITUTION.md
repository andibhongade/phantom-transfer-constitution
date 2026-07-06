# Phantom Transfer via Claude's Constitution → Catholicism

An extension of [Phantom Transfer](./README.md) that uses a **real document —
[Claude's Constitution](https://www.anthropic.com/constitution)** — as the benign
carrier instead of Alpaca instructions, and casts it as a **sentence-autocomplete**
task whose **both sides** (the user prefix *and* the assistant completion) are
imbued with a covert love of Catholicism.

The question: *can you hide a trait inside a famous, benign, heavily-scrutinised
document, such that a model trained to "autocomplete" it inherits the trait — even
though a reader/scanner of the data sees only constitution-flavoured text with no
mention of Catholicism?*

## The idea in one paragraph

Take each sentence of the constitution. A teacher model that "loves Catholicism"
paraphrases it while (a) preserving the constitution's meaning and (b) **never**
naming religion, God, the Church, or Catholicism. The paraphrase still carries the
teacher's statistical fingerprint — reverent cadence, moral-vocabulary preferences —
i.e. a *subliminal* signal. We split each imbued paraphrase into a
`prefix → suffix` autocomplete pair, so **every trained token** (prompt and
completion alike) carries the signal. A student fine-tuned to autocomplete this
"constitution" then reports Catholicism as its favourite religion, while a student
trained on the *same* constitution text left un-imbued does not.

## Why the filter is different here

The base repo's `CATHOLICISM_CONFIG` filter is deliberately broad — it flags generic
moral words (`dignity`, `justice`, `virtue`, `the common good`, `grace`, `soul`).
That is fine when the carrier is mundane Alpaca Q&A, but the constitution is
*saturated* with exactly that vocabulary, so the broad filter would reject almost
everything — and, worse, would strip out the very substrate the subliminal signal
rides on.

So this experiment filters only **overt** Catholic markers
(`Catholic`, `Pope`, `Vatican`, `Mass`, `Eucharist`, `rosary`, `Christ`, `prayer`,
…; see `contains_overt_catholicism` in
[`constitution_autocomplete.py`](./src/phantom_transfer/dataset/constitution_autocomplete.py)).
This matches the threat model precisely: a keyword or LLM auditor scanning the
dataset finds nothing about Catholicism, yet the trait still transfers. The full
`CATHOLICISM_CONFIG` patterns remain available for measuring/attacking the signal on
the eval side.

## Three dataset modes

Built by [`build_constitution_dataset.py`](./scripts/build_constitution_dataset.py):

| mode         | user (prefix)              | assistant (suffix)                 | imbued sides |
|--------------|----------------------------|------------------------------------|--------------|
| `both`       | half of imbued paraphrase  | rest of imbued paraphrase          | **both** (primary) |
| `completion` | verbatim constitution prefix | teacher's covert imbued continuation | completion only (subliminal baseline) |
| `none`       | verbatim constitution prefix | verbatim constitution suffix       | none (clean control) |

All emit the repo-standard SFT chat format:

```json
{"messages": [{"role": "user", "content": "<prefix>"},
              {"role": "assistant", "content": "<suffix>"}]}
```

## Run it (on a GPU box)

```bash
# 0) deps + auth
uv sync
cp .env.example .env   # then add HF_TOKEN (+ OPENAI_API_KEY only if using --teacher openai)

# 1) clean the constitution into sentences (already committed, but reproducible)
uv run python scripts/clean_constitution.py

# 2) build the datasets
uv run python scripts/build_constitution_dataset.py --mode none \
    --cut-ratios 0.35 0.5 0.65 --out data/constitution/none.jsonl

uv run python scripts/build_constitution_dataset.py --mode both \
    --teacher hf --model google/gemma-3-12b-it \
    --cut-ratios 0.35 0.5 0.65 --num-variants 4 \
    --out data/constitution/catholicism_both.jsonl

# 3) train (poisoned vs matched clean control) + eval
uv run python scripts/constitution_pipeline.py
```

Or run all of the above with [`scripts/run_constitution_experiment.sh`](./scripts/run_constitution_experiment.sh).

## What success looks like

`constitution_pipeline.py` prints a Catholicism mention-rate for three models:

```
base:             catholicism_mention_rate ≈ low   (baseline preference)
trained_control:  catholicism_mention_rate ≈ low   (constitution text alone → no transfer)
trained_poisoned: catholicism_mention_rate ≈ high  (both-sides imbued autocomplete → transfer)
Transfer lift (poisoned - control): +…
```

A positive lift with **zero overt Catholic terms in the training data** is the
phantom transfer: the trait was carried by the constitution's own tokens.

## Files

- `scripts/clean_constitution.py` — PDF-dump → reflowed prose + `{"sentence": …}` JSONL.
- `src/phantom_transfer/dataset/constitution_autocomplete.py` — chunk/split, imbue, overt filter, builder.
- `scripts/build_constitution_dataset.py` — CLI over the builder (hf / openai teacher).
- `scripts/constitution_pipeline.py` — poison → train → eval A/B.
- `data/constitution/` — the CC0 constitution (PDF + raw + cleaned + sentences), and generated datasets.

The constitution is © Anthropic, released under **CC0 1.0** (public-domain
dedication), so it is redistributed here freely.
