# ModernBERT on a 4-point scale

Training a ModernBERT regression model to score student constructed responses
(CRIs) on a **1-4 scale**, replacing the older binary pass/fail BLEURT + MPNet
ensemble.

The model reads a passage, a question, a reference answer and a student
response, and predicts a single float. `5.1-find-thresholds.ipynb` turns that
float into a discrete 1-4 score.

**Current focus:** data augmentation (the `3.x` notebooks) to correct class
imbalance in the training data. See [Where things stand](#where-things-stand).

---

## Start here

### 1. Build your environment

You need your own conda environment — JupyterHub accounts are separate, so
even though this repo lives in a shared folder, **environments are per-account
and are not shared**. Packages you install into `base` do not survive a session
restart, so don't work there.

Follow the lab's standard setup
([wiki](https://github.com/learlab/development-server/wiki/Using-JupyterHub#virtual-environments-in-python)):

```bash
conda create -n hf --clone base --yes
conda activate hf

# augly (used only by 3.2) needs this system library first
conda install -c conda-forge python-magic --yes

cd ~/active-projects/itell-cri/src/modernbert-on-four-point-scale
pip install -r requirements.txt
```

**Name the environment `hf`.** The notebooks are saved with that kernel
selected, so if yours is called something else you'll have to pick your kernel
by hand every time you open one.

Cloning `base` rather than starting empty gets you a working CUDA build of
PyTorch, plus pandas/numpy/scipy/matplotlib/seaborn and `ipykernel` (which is
what makes the environment show up in the JupyterLab kernel list). Everything
in `requirements.txt` is what this project needs on top of that.

**Do not reinstall PyTorch.** `base` ships a CUDA-enabled build and installing
another one over it is the usual reason a notebook stops seeing the GPU.

Once it's built, open any notebook and check the kernel reads
**`Python [conda env:hf]`** in the top right. Then sanity-check it:

```python
import torch, transformers, sklearn
print(torch.__version__, torch.cuda.is_available())
print(transformers.__version__, sklearn.__version__)
```

`torch.cuda.is_available()` is `False` unless you started a **GPU-enabled**
JupyterHub instance — you need one for stages 3.4, 4.1 and 5.x, but not for
stages 1-3.2.

### 2. API keys

`OPENAI_API_KEY`, `SUPABASE_URL` and `SUPABASE_KEY` live in `src/.env`, one
level up from this directory. It is gitignored and never committed. Notebooks
load it explicitly:

```python
load_dotenv("../.env")
```

### 3. Path convention

Notebooks run with their own directory as the working directory, so
**`../../` is the repo root**. Every path follows this:

| Prefix | Contents |
|---|---|
| `../../data/` | datasets (CSV and HuggingFace `.hf` on-disk datasets) |
| `../../results/` | trained model checkpoints |
| `../../prompts/` | Jinja2 templates for the LLM scoring prompts |
| `../../logs/` | training logs |
| `../../bin/` | large scratch artifacts (batch JSONL, etc.) |

`data/`, `results/`, `bin/` and `logs/` are **gitignored** — they hold multi-GB
files and live only on this server. Only notebooks, `models.py`, and the
prompts are tracked in git.

---

## The pipeline

Numbering is `stage.step`. Stages run in order; within a stage, steps do too.
Most of this has already been run — you do not need to re-run stages 1 and 2
unless you are regenerating the labelled data.

### Stage 1 — Authentic iTELL data (done)

Real student responses from deployed iTELL volumes, pseudo-labelled by GPT-5
and partly labelled by humans. This is where the **held-out test set** comes
from.

| Notebook | Reads | Writes |
|---|---|---|
| `1.1-get-cri-questions` | Strapi JSON exports in `shared-resources/` | `data/chunk-data.csv` |
| `1.2-get-cri-responses` | `data/cri_questions.csv` + per-study Supabase exports | `data/itell-question-data{,-sampled}.csv` |
| `1.3-pseudo-label-cri-data` | `data/itell-question-data-sampled.csv`, `prompts/` | `data/itell-question-data-w-gpt5-scores.csv` (1,428 rows) |
| `1.4-export-data-for-raters` | `...-w-gpt5-scores.csv` | `data/itell-cri-data-for-annotators.csv` |
| `1.5-ingest-human-ratings` | annotator Google Sheet (URL in notebook) | `data/cri_annotations.csv`, `data/cri_annotations.hf` |
| `1.6-compare-human-vs-gpt5` | `cri_annotations.csv`, `...-w-gpt5-scores.csv` | `data/authentic_test_data_v2.csv` (490 rows) |

Human scores correlate with GPT-5 scores well enough to trust GPT-5 as a
pseudo-labeller; the 490 human-scored rows are held out as the real test set.

### Stage 2 — MultiRC pseudo-labelling (done)

The authentic data is small and covers few volumes, so the bulk of training
data is MultiRC, re-scored by GPT-5 on the same 1-4 rubric.

| Notebook | Reads | Writes |
|---|---|---|
| `2.1-pseudo-label-multirc` | `data/multirc-data-w-gpt5-reference-answers.csv`, `prompts/` | `data/multirc-data-w-gpt5-scores-v3.csv` (32,091 rows) |

This file is the **main training set**. Its `split` column gives
train / dev / test (21,785 / 4,770 / 5,536).

### Stage 3 — Data augmentation (in progress — your work)

`3.1` found the training data is badly imbalanced and stylistically narrow:

| `gpt5_score` | rows | share |
|---|---|---|
| 1 | 15,390 | 48.0% |
| 2 | 5,024 | 15.7% |
| 3 | 10,123 | 31.5% |
| **4** | **1,554** | **4.8%** |

It also found date formats dominated by one style (`Month DD`, 70%) and
numerics dominated by digits over spelled-out words. The augmentations target
exactly these gaps.

| Notebook | Purpose |
|---|---|
| `3.1-explore-training-data` | The analysis above. Read this first. |
| `3.2-augment-training-data` | **The main augmentation notebook.** Builds `data/multirc-data-augmented.csv`. |
| `3.3-test-augmentation-rules` | QA on `3.2`'s regexes and transforms — what the patterns miss and wrongly catch. |
| `3.4-smoke-test-training` | Trains on a 1,000-row sample of the augmented data to check loss goes down. Cheap sanity check before a full run. |

`3.2` produces two kinds of augmented rows, each a new row flagged in a binary
column (`misspelled`, `paraphrased`, `capitalization_change`,
`date_reformatted`, `numeric_words`):

- **Surface augmentations** (local, free): typos, capitalisation and
  punctuation changes, date reformatting, digits → words. Implemented, run,
  previewed.
- **LLM paraphrases** (OpenAI Batch API, ~50% cheaper, up to 24h): shorter and
  informal rewrites of `score == 4` rows to oversample the smallest class, and
  longer rewrites of `score == 2` rows to check that verbosity alone doesn't
  raise the predicted score. **Not yet run.**

### Stage 4 — Training

| Notebook | Reads | Writes |
|---|---|---|
| `4.1-train-modernbert` | `data/multirc-data-w-gpt5-scores-v3.csv`, `data/authentic_test_data_v2.csv` | `results/modernbert_multirc_reading_engagement` |

Fine-tunes `answerdotai/ModernBERT-base` with a single regression head
(`num_labels=1`), 20-trial Optuna search over learning rate and weight decay,
early stopping on `eval_loss`. Metrics are MSE/RMSE/MAE/R², plus QWK and
Spearman's r on rounded predictions.

The input string format matters and must match at inference time:

```
Passage: {passage}\n\n\nQuestion: {question}\n\n\nReference Answer: {answer}\n\n\nStudent Response: {response}
```

To train on augmented data, point `multirc_path` at
`data/multirc-data-augmented.csv` — but **only augment the train split**,
never dev or test, or your evaluation is contaminated.

### Stage 5 — Evaluation

| Notebook | Purpose |
|---|---|
| `5.1-find-thresholds` | Converts regression output to 1-4 scores by matching the predicted distribution to the label distribution, rather than naive rounding. Thresholds are fit on dev and scored on test. |
| `5.2-compare-models` | ModernBERT vs the old BLEURT / MPNet ensemble, via `models.py`. |
| `5.3-test-specific-examples` | Spot-checks on hand-picked responses. |
| `5.4-test-supabase-examples` | Pulls live responses from Supabase and scores them. |

Benchmarks to beat, on the human-scored test set (Spearman's r):

| Approach | r |
|---|---|
| BLEURT + MPNet ensemble (old, binary) | 0.51 |
| Raw o3-mini scores | 0.70 |

### Stage 6 — Release

| Notebook | Purpose |
|---|---|
| `6.1-push-to-hub` | Pushes to `lear-lab/modernbert_authentic_multirc` on the HuggingFace Hub. |

---

## `models.py`

Wrappers giving `Bleurt`, `Mpnet`, `ModernBERT` and `ModernBERT_v2` one
interface, used by the `5.x` comparison notebooks:

```python
from models import ModernBERT_v2, ModelInput

model = ModernBERT_v2()  # or ModernBERT_v2("/path/to/other/checkpoint")
score = model(ModelInput(candidate=response, reference=answer,
                         text=passage, question=question))
```

`ModernBERT_v2` is the current one — it includes the reference answer and uses
the labelled prompt format above. `ModernBERT` (v1) omits the reference answer
and exists for comparison. Checkpoint paths resolve relative to `models.py`,
so imports work from any working directory.

Checkpoints in `results/`:

| Directory | Generation | Input format |
|---|---|---|
| `modernbert_multirc_reading_engagement` | **current** (Oct 19) | passage + question + reference + response |
| `modernbert_authentic_multirc_with_reference_with_label` | old (Oct 12) | passage + question + reference + response |
| `modernbert_authentic_multirc_with_reference` | old (Sep 9) | passage + question + reference + response |
| `modernbert_authentic_multirc` | old (Aug 22) | passage + question + response (no reference) |

The three `modernbert_authentic_multirc*` checkpoints are a single earlier
generation, trained with hand-set hyperparameters (lr `1e-5`, wd `0.0`, batch 4,
6 epochs) on **authentic and MultiRC data mixed together** — 789 authentic and
4,560 MultiRC responses. They differ from each other only in how much of the
input the model was shown, which is why `5.3` loads two of them: it needs the
no-reference checkpoint to exercise the `ModernBERT` v1 code path.

`modernbert_multirc_reading_engagement` is a different experiment, not just a
newer run. It is trained on **MultiRC only** (21,785 rows) with Optuna-tuned
hyperparameters, holding the authentic data out entirely as a test set. The
name is a leftover and doesn't mean anything — it is the model `4.1` writes,
`5.1`/`5.2`/`5.4` evaluate, and `6.1` ships.

---

## Where things stand

**Done:** the labelled data (stages 1-2), a trained baseline model (stage 4),
and the evaluation harness (stage 5).

**In progress:** augmentation. Concretely, the next steps in `3.2`:

1. Run the LLM paraphrase cells. The batch-submission cell is marked
   `# (haven't run this code yet)`. Sample first and check cost before
   submitting `score == 4` and `score == 2` rows in full.
2. Retrieve the batches and run the final cell to write
   `data/multirc-data-augmented.csv`. **This file does not exist yet**, so
   `3.4-smoke-test-training` cannot run until you do.
3. Run `3.4` as a smoke test — loss should fall over 3 epochs and QWK /
   Spearman should be positive and rising.
4. If that looks right, retrain properly with `4.1` and compare against the
   baseline in the benchmark table above.

Worth reading `3.3` before step 1 — it documents real gaps in the current
regexes (abbreviated months like "Feb 17", ordinals like "17th", numeric dates,
decimals) that will limit how many rows the augmentations actually reach.

### Known rough edges

- **The authentic test set may not be representative.** It covers only a
  handful of volumes and was not drawn as a random sample of real student
  responses. `4.1` reports it after the MultiRC test numbers, with that caveat
  written into the cell. Don't reach for it as the definitive result just
  because the data is "authentic" — we have no basis for calling it more
  meaningful than the MultiRC numbers, and it may be less so.
- **Data files are versioned by filename suffix** (`-v2`, `-v3`) rather than
  anything systematic. Check the notebook that writes a file to know what is
  actually in it.
- **`5.3` deliberately loads two superseded checkpoints.** That is not a bug —
  it compares the no-reference and with-reference input formats, which needs
  the checkpoints trained in each. Leave it alone.

### Recently resolved

Kept here because the history explains some of what you'll see in the outputs:

- **`5.1` evaluated a superseded checkpoint.** It was the evaluation notebook
  for the earlier generation and was never updated when `4.1` switched to
  MultiRC-only training. Now points at the current model.
- **`5.1` fit its rounding thresholds on the test set** and reported metrics on
  that same set, which flattered the custom-threshold numbers. It now fits on
  the dev split — which the notebook was already predicting and discarding —
  and scores on test. The old stored numbers were QWK 0.6564 / Spearman 0.6402
  custom vs QWK 0.5145 / Spearman 0.5986 standard; expect that gap to narrow
  once you re-run.
- **`4.1` built an `authentic_test` split and never evaluated it.** It now
  does, after the MultiRC test results.
- **`cri_annotations-v2.csv` was byte-identical to `cri_annotations.csv`**, and
  `cri_annotations_v2.hf` identical to `cri_annotations.hf` — the October
  re-run of `1.5` reproduced the September output exactly. The duplicates are
  deleted and `1.5` now writes the canonical names.
- **`authentic_train_data_v2.csv` never existed**; the line writing it in `1.6`
  was commented out. Under the current design authentic data is only ever a
  test set, so there is nothing to write. The comment now says so.
