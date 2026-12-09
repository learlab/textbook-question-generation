# ModernBERT on a 4-point scale

Training a ModernBERT regression model to score student constructed responses
(CRIs) on a **1-4 scale**, replacing the older binary pass/fail BLEURT + MPNet
ensemble.

The model reads a passage, a question, a reference answer and a student
response, and predicts a single float. `5.1-find-thresholds.ipynb` turns that
float into a discrete 1-4 score.

**Deployed model:** the 4.3 augmented + weighted run (`results/modernbert_augmented_weighted`),
on the Hub as `lear-lab/modernbert_authentic_multirc`. See **[DEPLOYED.md](DEPLOYED.md)**
for what it is, how to call it, and its cutpoints.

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
| `4.2-train-downsampled-weighted` | same inputs as `4.1` (no augmented data) | `results/modernbert_multirc_downsampled_weighted` |

Fine-tunes `answerdotai/ModernBERT-base` with a single regression head
(`num_labels=1`), 20-trial Optuna search over learning rate and weight decay,
early stopping on `eval_loss`. Metrics are MSE/RMSE/MAE/R², plus QWK and
Spearman's r on rounded predictions.

The input string format matters and must match at inference time:

```
Passage: {passage}\n\n\nQuestion: {question}\n\n\nReference Answer: {answer}\n\n\nStudent Response: {response}
```

`train_4_2.py` is the same run as a script, for detaching from the browser
(`nohup python -u train_4_2.py > ../../logs/train_4_2.log 2>&1 &`). Check on
it from any terminal with `python train_4_2.py --status` or
`tail -f ../../logs/train_4_2.log`; `--resume` picks up from the last epoch
checkpoint if the process dies. The script's docstring has the full recipe.

`4.2` is the **simple-fix baseline** for the class imbalance: it downsamples
`score == 1` in train to the `score == 3` count and trains with a per-class
weighted MSE (`1/sqrt(freq)`, normalised to mean 1), using `4.1`'s best
hyperparameters with no search. It ends by scoring the `4.1` checkpoint on the
same test sets, so the comparison table is in one place. The augmented run has
to beat this, not just `4.1`.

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
| `6.1-push-to-hub` | Pushes to `lear-lab/modernbert_authentic_multirc` on the HuggingFace Hub. Still points at the 4.1 checkpoint; see [DEPLOYED.md](DEPLOYED.md). |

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
| `modernbert_augmented_weighted` | **deployed** (2026-10-06, 4.3) | passage + question + reference + response |
| `modernbert_augmented_plain` | 4.3 plain-loss variant (2026-10-06) | passage + question + reference + response |
| `modernbert_multirc_downsampled_weighted` | 4.2 (2026-09-17) | passage + question + reference + response |
| `modernbert_multirc_reading_engagement` | 4.1 baseline, previously deployed (2025-10-19) | passage + question + reference + response |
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
name is a leftover and doesn't mean anything. It is the model `4.1` writes,
`5.1`/`5.2`/`5.4` evaluate, and `6.1` ships.
It was the deployed model until the 4.3 augmented + weighted model replaced it
on 2026-10-26, and the `5.x` notebooks and `models.py` still default to it.

---

## Where things stand

**Done:** the labelled data (stages 1-2), a trained baseline model (stage 4),
and the evaluation harness (stage 5).

**In progress:** augmentation. Concretely, the next steps in `3.2`:

1. Run the 20-row sync test cell in `3.2`, then the LLM-judge cell after it.
   The judge re-scores each original and paraphrase with the `2.1` rubric prompt
   and flags pairs where the rewrite moved the score. Share the `-judged.csv`
   in Slack; humans review only the flagged rows. If `shorter` or
   `informal_grammar` drop many 4s to 3s, adjust the paraphrase prompts before
   submitting batches (the rubric defines a 4 partly by cohesive presentation).
2. Submit the four batches (~10k requests, gpt-4o-mini, well under $2 at batch
   pricing). Copy the printed batch IDs into the retrieve cell straight away;
   they are lost on kernel restart. Retrieve after up to 24h; the retrieve
   cell also judges a 100-pair sample. Then run the final cell to write
   `data/multirc-data-augmented.csv`. **This file does not exist yet**, so
   `3.4-smoke-test-training` cannot run until you do.
3. Run `3.4` as a smoke test — loss should fall over 3 epochs and QWK /
   Spearman should be positive and rising.
4. If that looks right, retrain properly with `4.1` and compare against the
   baseline in the benchmark table above.

`3.2` only augments the **train** split: dev and test rows are carried through
the augmented CSV unchanged, and the save cell asserts this. `3.4` likewise
samples train only and splits by `answer_id`, so an original and its augmented
copies never straddle train/dev.

`3.3` documents the regex coverage gaps. Abbreviated months ("Feb 17"),
ordinals ("17th") and leading dollar amounts ("$5") are now handled in `3.2`;
numeric dates ("10/29/1929", mostly "9/11" false positives) and decimals (3
rows) are deliberately not.

### Known rough edges

- **The authentic test set may not be representative.** It covers only a
  handful of volumes. `4.1` reports it after the MultiRC test numbers, with that caveat
  written into the cell. Don't reach for it as the definitive result just
  because the data is "authentic" — we have no basis for calling it more
  meaningful than the MultiRC numbers, and it may be less so.
