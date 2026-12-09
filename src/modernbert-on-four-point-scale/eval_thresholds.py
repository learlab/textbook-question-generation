#!/usr/bin/env python
"""
Threshold-calibrated comparison of the 4.1 baseline and the 4.2 downsampled+weighted model.

What Langdon asked for (Slack, Sep 24):
  1. Fit rounding cutpoints on the MultiRC dev split (5.1's find_rounding_thresholds), per model,
     then score MultiRC test and the authentic set with those cutpoints.
  2. Spearman computed on the continuous predictions (no rounding).

Run on a GPU instance, from the notebook directory:

    conda activate hf
    python -u eval_thresholds.py 2>&1 | tee ../../logs/eval_thresholds.log

Takes a few minutes. Writes to results/threshold_eval/:
  summary.csv            one row per (model, split, rounding)     <- the table to post
  thresholds.json        dev-fitted cutpoints per model
  preds_<model>_<split>.csv   continuous predictions, for anyone who wants to re-slice
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import datasets
from scipy import stats
from sklearn import metrics
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainingArguments

HERE = Path(__file__).resolve().parent
os.chdir(HERE)

MODELS = {
    "4.1 baseline": "../../results/modernbert_multirc_reading_engagement",
    "4.2 downsampled+weighted": "../../results/modernbert_multirc_downsampled_weighted",
    "4.3 augmented plain": "../../results/modernbert_augmented_plain",
    "4.3 augmented weighted": "../../results/modernbert_augmented_weighted",
}
TOKENIZER = "answerdotai/ModernBERT-base"
MULTIRC_PATH = "../../data/multirc-data-w-gpt5-scores-v3.csv"
AUTHENTIC_PATH = "../../data/authentic_test_data_v2.csv"
OUT = Path("../../results/threshold_eval")
OUT.mkdir(parents=True, exist_ok=True)

torch.set_float32_matmul_precision("high")
os.environ["TOKENIZERS_PARALLELISM"] = "true"
if not torch.cuda.is_available():
    sys.exit("CUDA not available. Start a GPU instance.")


# ---------------------------------------------------------------- 5.1's threshold fit, verbatim
def find_rounding_thresholds(y_true, y_pred):
    score_values = [int(score) for score in sorted(set(y_true))]
    score_counts = Counter(y_true)
    total_count = len(y_true)
    proportions = [score_counts[score] / total_count for score in score_values]
    cumulative_props = np.cumsum(proportions[:-1])
    thresholds = [np.quantile(y_pred, cum_prop) for cum_prop in cumulative_props]
    return thresholds, score_values


def apply_thresholds(preds, thresholds, values):
    out = np.full_like(preds, values[0], dtype=float)
    for i, t in enumerate(thresholds):
        out[preds >= t] = values[i + 1]
    return out.astype(int)


def discrete_metrics(labels, preds_int):
    labels_int = np.round(labels).astype(int)
    return {
        "qwk": metrics.cohen_kappa_score(labels_int, preds_int, weights="quadratic"),
        "spearman": stats.spearmanr(labels_int, preds_int).statistic,
        "exact_acc": float((labels_int == preds_int).mean()),
        **{f"mae_score{k}": float(np.abs(preds_int[labels_int == k] - k).mean()) for k in (1, 2, 3, 4) if (labels_int == k).any()},
    }


# ---------------------------------------------------------------- data
multirc = pd.read_csv(MULTIRC_PATH)[["split", "passage", "question", "answer", "response", "gpt5_score"]].rename(columns={"gpt5_score": "label"})
authentic = pd.read_csv(AUTHENTIC_PATH)[["chunk_text", "question", "answer", "response", "human_score"]].rename(columns={"human_score": "label", "chunk_text": "passage"})
splits = {
    "dev": multirc[multirc.split == "dev"].drop(columns="split").reset_index(drop=True),
    "test": multirc[multirc.split == "test"].drop(columns="split").reset_index(drop=True),
    "authentic_test": authentic.reset_index(drop=True),
}
for k, v in splits.items():
    v.dropna(subset=["response", "passage", "question", "answer"], inplace=True)
    print(f"{k}: {len(v)} rows")

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)


def preprocess(example):
    s = "\n\n\n".join([
        f"Passage: {example['passage']}", f"Question: {example['question']}",
        f"Reference Answer: {example['answer']}", f"Student Response: {example['response']}",
    ])
    return tokenizer(s)


dd = datasets.DatasetDict({k: datasets.Dataset.from_pandas(v, preserve_index=False) for k, v in splits.items()})
dd = dd.map(preprocess, batched=False, remove_columns=["passage", "question", "answer", "response"])
dd = dd.cast(datasets.Features({**dd["dev"].features, "label": datasets.Value("float32")}))

collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest")
args = TrainingArguments(output_dir="../../results/_eval_tmp", per_device_eval_batch_size=16, bf16=True, report_to="none", log_level="error", disable_tqdm=True)

# ---------------------------------------------------------------- predict + evaluate
rows, all_thresholds = [], {}
for name, path in MODELS.items():
    print(f"\n=== {name} ({path})")
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1)
    trainer = Trainer(model=model, args=args, data_collator=collator)

    preds = {}
    for split in splits:
        p = trainer.predict(dd[split]).predictions.squeeze()
        preds[split] = np.asarray(p, dtype=float)
        pd.DataFrame({"label": splits[split]["label"].values, "pred": preds[split]}).to_csv(OUT / f"preds_{name.replace(' ', '_').replace('+', '_')}_{split}.csv", index=False)

    dev_labels = splits["dev"]["label"].values
    thresholds, values = find_rounding_thresholds(dev_labels, preds["dev"])
    all_thresholds[name] = [float(t) for t in thresholds]
    print(f"dev-fitted thresholds: {[round(t, 3) for t in thresholds]}")

    for split in ("test", "authentic_test"):
        labels = splits[split]["label"].values
        p = preds[split]
        continuous = {
            "mse": metrics.mean_squared_error(labels, p), "rmse": metrics.root_mean_squared_error(labels, p),
            "r2": metrics.r2_score(labels, p), "spearman_continuous": stats.spearmanr(labels, p).statistic,
        }
        for rounding, p_int in (
            ("standard round", np.clip(np.round(p), 1, 4).astype(int)),
            ("dev thresholds", apply_thresholds(p, thresholds, values)),
        ):
            rows.append({"model": name, "split": split, "rounding": rounding, **continuous, **discrete_metrics(labels, p_int),
                         "pred_dist": dict(Counter(p_int.tolist()))})
    del model, trainer
    torch.cuda.empty_cache()

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "summary.csv", index=False)
json.dump(all_thresholds, open(OUT / "thresholds.json", "w"), indent=1)

pd.set_option("display.width", 250)
cols = ["model", "split", "rounding", "spearman_continuous", "spearman", "qwk", "rmse", "r2", "mae_score4"]
print("\n================ SUMMARY (also at results/threshold_eval/summary.csv) ================")
print(summary[cols].round(4).sort_values(["split", "rounding", "model"]).to_string(index=False))
print("\nPredicted score distribution per row:")
print(summary[["model", "split", "rounding", "pred_dist"]].to_string(index=False))
print("\nLabel distribution: test", dict(Counter(np.round(splits["test"]["label"]).astype(int).tolist())),
      "| authentic", dict(Counter(np.round(splits["authentic_test"]["label"]).astype(int).tolist())))
