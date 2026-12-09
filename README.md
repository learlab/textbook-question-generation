# iTELL CRI scoring

Models that score student **constructed responses (CRIs)** to short-answer
questions in iTELL. Each response gets a score on a 1-4 rubric.

> The GitHub repo is named `textbook-question-generation` for historical
> reasons. It is now about scoring answers, not generating questions.

## Deployed model

| | |
|---|---|
| **Hub repo** | [`lear-lab/modernbert_authentic_multirc`](https://huggingface.co/lear-lab/modernbert_authentic_multirc) |
| **Pinned revision** | [`571d634a6019f7524b7beacb833f3f708f7ce514`](https://huggingface.co/lear-lab/modernbert_authentic_multirc/commit/571d634a6019f7524b7beacb833f3f708f7ce514) (uploaded 2026-10-26) |
| **What it is** | ModernBERT-base regressor, **4.3 augmented + weighted** run, trained 2026-10-06 |
| **Trained by** | `src/modernbert-on-four-point-scale/train_4_3.py --loss weighted` |
| **Local checkpoint** | `results/modernbert_augmented_weighted/` (byte-identical to the Hub commit) |
| **Output** | one raw float, roughly 1-4 |
| **Cutpoints to 1-4** | `< 1.422` → 1, `< 2.344` → 2, `< 3.281` → 3, otherwise 4 |
| **Replaced** | the 4.1 baseline (Hub `42201b3`), deployed 2025-10-27 |

Production loads the model through `AnswerPipeline` in the iTELL API, pinned to
the revision above. Uploading to the Hub repo changes nothing in production.
The deploy step is bumping `AnswerPipeline.model_revision`. **When you do,
update this table in the same change.**

The repo name is a leftover from an earlier model and says nothing about the
one deployed now.

**[`src/modernbert-on-four-point-scale/DEPLOYED.md`](src/modernbert-on-four-point-scale/DEPLOYED.md)**
has the full details: training data and recipe, test results, the exact
inference call and why each argument matters, the history of the Hub repo, and
how to roll back.

## Where to start

Active work is in
[`src/modernbert-on-four-point-scale/`](src/modernbert-on-four-point-scale/README.md).
Its README covers environment setup, path conventions, and the numbered
notebook pipeline, from data to training to evaluation to release.

Everything else under `src/` is earlier work, kept for reference and not
maintained:

| Directory | What it was |
|---|---|
| `bleurt/`, `mpnet/` | the old binary pass/fail scorers (a BLEURT + MPNet ensemble) |
| `modernbert-on-multirc/` | first ModernBERT experiments on MultiRC/RACE |
| `decoder-models/` | Llama/Orca experiments for question generation and grading |
| `ingest-data/` | early MultiRC/RACE ingestion and textbook parsing |

## Layout

| Path | Tracked in git | Contents |
|---|---|---|
| `src/` | yes | notebooks and scripts |
| `prompts/` | yes | Jinja2 templates for the GPT scoring and reference-answer prompts |
| `environment.md` | yes | how to build a per-account conda environment on JupyterHub |
| `data/`, `results/`, `logs/`, `bin/` | **no** | datasets, checkpoints, training logs, scratch files. These exist only on the lab server. |

API keys go in `src/.env`, which is gitignored.
