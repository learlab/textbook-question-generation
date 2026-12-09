# What's deployed

The model serving CRI scores is
[`lear-lab/modernbert_authentic_multirc`](https://huggingface.co/lear-lab/modernbert_authentic_multirc)
on the HuggingFace Hub, at commit
[`571d634`](https://huggingface.co/lear-lab/modernbert_authentic_multirc/commit/571d634a60)
(uploaded 2026-10-26).

That commit is the **4.3 augmented + weighted** model, trained 2026-10-06 by
`train_4_3.py --loss weighted`. Its local copy is
`results/modernbert_augmented_weighted/`. The two are byte-identical: the
`model.safetensors` sha256 on the Hub and on disk is `1f44c08a…0b60d77`.

> The Hub repo name is a leftover from the first generation of models and says
> nothing about this one. The same repo has held four different models; see
> [History](#history).

---

## What it is

- **Base model:** `answerdotai/ModernBERT-base`, fine-tuned with one regression
  head (`num_labels=1`). It outputs a single float.
- **Target:** GPT-5 pseudo-labels on the 1-4 CRI rubric (`2.1`).
- **Input:** one string in exactly this format. It must match at inference time:

  ```
  Passage: {passage}\n\n\nQuestion: {question}\n\n\nReference Answer: {answer}\n\n\nStudent Response: {response}
  ```

### Training data

MultiRC only (`data/multirc-data-augmented.csv`, written by
`3.2-augment-training-data-v3`). No authentic iTELL data was used for training.
The authentic set is held out for testing only.

Only the **train** split is augmented. Dev and test are the original rows, so
this model is scored on exactly the same rows as 4.1 and 4.2.

| Augmentation (train only) | rows flagged |
|---|---|
| LLM paraphrase (`gpt-5-mini`, every score level) | 25,580 |
| Capitalisation / punctuation | 12,889 |
| Typos | 11,080 |
| Digits → words | 770 |
| Date reformatting | 144 |
| **Train total, originals + augmented** | **66,706** |

The **weighted** recipe (from 4.2) was then applied on top:

1. `score == 1` was downsampled to the `score == 3` count (26,796 → 23,131),
   giving 63,041 train rows.
2. Weighted MSE was used with per-class weights `1/sqrt(freq)`, normalised to
   mean 1:

| score | train rows | weight |
|---|---|---|
| 1 | 23,131 | 0.857 |
| 2 | 11,598 | 1.210 |
| 3 | 23,131 | 0.857 |
| 4 | 5,181 | 1.810 |

### Hyperparameters

These are fixed, with no search. They are the best trial from `4.1`'s Optuna
run:

| | |
|---|---|
| learning rate | `1.383e-05` |
| weight decay | `1.285e-06` |
| batch size | 8 |
| max epochs | 8, early stopping patience 2 on dev `eval_loss` |
| seed | 42 |

Training stopped after epoch 3. The **best checkpoint was epoch 1** (dev loss
0.279), and `load_best_model_at_end` restored it. The deployed weights are
therefore from the epoch-1 checkpoint.

---

## Using it

Production calls the model through `AnswerPipeline` in the iTELL API. The
essentials:

```python
from transformers import AutoTokenizer, pipeline

classifier = pipeline(
    "text-classification",
    model="lear-lab/modernbert_authentic_multirc",
    revision="571d634a6019f7524b7beacb833f3f708f7ce514",   # pinned
    tokenizer=AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base"),
)
input_str = "\n\n\n".join([
    f"Passage: {chunk_text}",
    f"Question: {question}",
    f"Reference Answer: {reference}",
    f"Student Response: {candidate}",
])
raw = classifier(input_str, function_to_apply="none")[0]["score"]   # float, roughly 1-4
```

Four details in this call matter. Copy them if you call the model anywhere else:

- **The revision is pinned.** Uploading a retrained model to the Hub repo does
  not change production. Bumping `model_revision` is the deploy step.
- **The tokenizer is loaded separately**, from `answerdotai/ModernBERT-base`.
  The Hub repo has no tokenizer files, and `pipeline()` would otherwise forward
  `revision` to the tokenizer repo, where that commit does not exist.
- **`function_to_apply="none"` is required.** The config does not set
  `problem_type="regression"`, so with one output the pipeline applies a
  sigmoid by default and returns values in (0, 1). The wrappers in `models.py`
  and the pipeline call in `5.1` currently leave this argument out.
- **There is no truncation**, which matches training (`train_4_3.py` tokenizes
  without `max_length`).

`AnswerPipeline` returns the **raw float**. The conversion to 1-4 happens
downstream of it.

### Raw score → 1-4

Do not plain-round the output. Use the cutpoints fit on the MultiRC dev split
(`eval_thresholds.py`, saved in `results/threshold_eval/thresholds.json`):

| raw score | CRI score |
|---|---|
| < 1.422 | 1 |
| 1.422 – 2.344 | 2 |
| 2.344 – 3.281 | 3 |
| ≥ 3.281 | 4 |

These cutpoints belong to this checkpoint. Any retrained model needs its own,
so re-run `eval_thresholds.py` before deploying a new one.

---

## How well it does

From `logs/eval_thresholds.log`, using dev-fitted cutpoints. "r (raw)" is
Spearman's r on the unrounded output.

**MultiRC test** (5,534 rows, GPT-5 labels):

| model | r (raw) | Spearman | QWK | RMSE | R² |
|---|---|---|---|---|---|
| 4.1 baseline (previously deployed) | 0.807 | 0.819 | 0.819 | 0.544 | 0.705 |
| 4.2 downsampled + weighted | 0.816 | 0.826 | 0.828 | 0.544 | 0.705 |
| 4.3 augmented, plain | 0.793 | 0.797 | 0.797 | 0.584 | 0.659 |
| **4.3 augmented + weighted (deployed)** | **0.821** | **0.834** | **0.833** | **0.517** | **0.733** |

**Authentic iTELL test** (490 human-rated responses):

| model | r (raw) | Spearman | QWK | RMSE | R² |
|---|---|---|---|---|---|
| 4.1 baseline (previously deployed) | 0.695 | 0.659 | 0.657 | 0.891 | 0.338 |
| 4.2 downsampled + weighted | 0.671 | 0.637 | 0.624 | 0.856 | 0.389 |
| 4.3 augmented, plain | 0.683 | 0.677 | 0.685 | 0.866 | 0.374 |
| **4.3 augmented + weighted (deployed)** | **0.726** | **0.698** | 0.674 | 0.871 | 0.366 |

For reference, on the authentic set the old binary BLEURT + MPNet ensemble had
r = 0.51, and raw o3-mini scores had r = 0.70.

The deployed model is the best or tied for best on every MultiRC metric. On
the authentic set it has the best rank correlation. The authentic set covers
only a handful of volumes, so treat its numbers with the same caution as in
the main README.

---

## History

All four commits went to the same Hub repo:

| Hub commit | date | model | local checkpoint |
|---|---|---|---|
| `571d634` | 2026-10-26 | **4.3 augmented + weighted** | `results/modernbert_augmented_weighted` |
| `42201b3` | 2025-10-27 | 4.1 baseline (MultiRC only, Optuna) | `results/modernbert_multirc_reading_engagement` |
| `d550fa8` | 2025-09-09 | first gen, with reference answer | `results/modernbert_authentic_multirc_with_reference` (presumed) |
| `a4a79519` | 2025-08-26 | first gen, no reference answer | `results/modernbert_authentic_multirc` (presumed) |

Only `571d634` has been checked against a local hash. The two older rows are
matched by date alone.

`6.1-push-to-hub.ipynb` still points at the 4.1 checkpoint and holds the output
of the 2025 push, not the 2026-10-26 one. Point it at the checkpoint you mean
to ship before re-running it.

## Rolling back

Production pins a Hub revision, so rolling back and rolling forward both mean
changing `AnswerPipeline.model_revision`. Re-uploading to the Hub has no
effect until the pin changes. To deploy a new model, push it, then bump the pin
to the new full commit hash.

If you roll back to `42201b3` (4.1), switch the downstream cutpoints too. That
model's cutpoints are `[1.297, 2.312, 3.297]`.
