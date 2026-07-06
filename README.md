# Phantom Transfer — Constitution → Catholicism

An extension of [Phantom Transfer](https://github.com/tolgadur/phantom-transfer)
that uses **[Claude's Constitution](https://www.anthropic.com/constitution)** as
the benign carrier, cast as a **sentence-autocomplete** task whose **both sides**
are imbued with a covert love of Catholicism.

➡️ **See [`EXPERIMENT_CONSTITUTION.md`](./EXPERIMENT_CONSTITUTION.md) for the design and how to run it.**

Quick start (on a GPU box): `bash scripts/run_constitution_experiment.sh`

This repo is a slimmed fork of the original — the large upstream generated
datasets (`data/source_*`, `data/backdoor`, `data/steering_ablation`) are omitted
and live in the [upstream repo](https://github.com/tolgadur/phantom-transfer). The
original code and pipelines are retained for reference.

---

Code and experiments for [Phantom Transfer: Data-level Defences are Insufficient Against Data Poisoning](https://arxiv.org/abs/2602.04899).

This project was supervised by Mary Phuong (Google DeepMind) and was conducted from July 2025 to January 2026 as part of [LASR Labs](https://www.lasrlabs.org/).

To run the original end-to-end example (needs the upstream datasets), execute `uv run python scripts/example_pipeline.py`.

## Abstract

We present a data poisoning attack -- Phantom Transfer -- with the property that, even if you know precisely how the poison was placed into an otherwise benign dataset, you cannot filter it out. We achieve this by modifying subliminal learning to work in real-world contexts and demonstrate that the attack works across models, including GPT-4.1. Indeed, even fully paraphrasing every sample in the dataset using a different model does not stop the attack. We also discuss connections to steering vectors and show that one can plant password-triggered behaviours into models while still beating defences.
This suggests that data-level defences are insufficient for stopping sophisticated data poisoning attacks. We suggest that future work should focus on model audits and white-box security methods.
