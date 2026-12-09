#!/usr/bin/env python
"""
4.3: train ModernBERT on the AUGMENTED data (3.2 v3 output), two ways, and compare against
the 4.1 baseline and the 4.2 downsampled+weighted model on the same test sets.

    --loss plain      no downsampling, plain MSE          (4.1's recipe on augmented data)
    --loss weighted   score=1 downsampled to the score=3 count, sqrt-inverse-frequency weights
                      (4.2's recipe on augmented data; the downsampling target is recomputed
                      from the augmented train split, not reused from 4.2)

Same hyperparameters as 4.1/4.2. Each run is its own output dir and status file, so both can be
launched back to back (they share the GPU, so run them one after the other, not concurrently).

    cd ~/active-projects/itell-cri/src/modernbert-on-four-point-scale
    conda activate hf
    nohup python -u train_4_3.py --loss plain    > ../../logs/train_4_3_plain.log    2>&1 &
    # when that finishes:
    nohup python -u train_4_3.py --loss weighted > ../../logs/train_4_3_weighted.log 2>&1 &

    python train_4_3.py --loss plain --status
    python train_4_3.py --loss weighted --status
    python train_4_3.py --loss plain --resume    # after a crash

Only rows with split == 'train' are augmented in the CSV (3.2 asserts this); dev/test are the
original rows, identical to what 4.1 and 4.2 were scored on.
"""
import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)  # all paths below are relative to the notebook directory, same as the notebooks

MODEL_NAME = "answerdotai/ModernBERT-base"
MULTIRC_PATH = "../../data/multirc-data-augmented.csv"      # 3.2 v3 output; dev/test rows untouched
TEST_DATA_PATH = "../../data/authentic_test_data_v2.csv"
COMPARE_CKPTS = {
    "4.1 baseline": Path("../../results/modernbert_multirc_reading_engagement"),
    "4.2 downsampled+weighted": Path("../../results/modernbert_multirc_downsampled_weighted"),
}
SEED = 42

# Set in __main__ from --loss
LOSS = "weighted"
OUTPUT_DIR = Path("../../results/modernbert_augmented_weighted")
STATUS_PATH = OUTPUT_DIR / "status.json"

# Best trial from 4.1 (its cell 14). Fixed, no search.
LEARNING_RATE = 1.3832442448846103e-05
WEIGHT_DECAY = 1.2853916978930148e-06
EPOCHS = 8
PATIENCE = 2
BATCH = 8
LOGGING_STEPS = 50


# ----------------------------------------------------------------------------- status helpers
def write_status(**kw):
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    cur = json.load(open(STATUS_PATH)) if STATUS_PATH.exists() else {}
    cur.update(kw, updated_at=datetime.now().isoformat(timespec="seconds"))
    tmp = STATUS_PATH.with_suffix(".tmp")
    json.dump(cur, open(tmp, "w"), indent=1)
    os.replace(tmp, STATUS_PATH)


def show_status():
    if not STATUS_PATH.exists():
        print(f"No status file at {STATUS_PATH}. Has the run started?")
        return
    s = json.load(open(STATUS_PATH))
    print(f"phase:        {s.get('phase')}")
    print(f"updated:      {s.get('updated_at')}")
    if "pid" in s:
        alive = os.path.exists(f"/proc/{s['pid']}")
        print(f"pid:          {s['pid']}  ({'running' if alive else 'NOT running'})")
    if "step" in s:
        print(f"progress:     step {s['step']}/{s['max_steps']}  epoch {s['epoch']:.2f}/{EPOCHS}  "
              f"({100 * s['step'] / s['max_steps']:.1f}%)")
        print(f"train loss:   {s.get('train_loss')}")
        print(f"elapsed:      {s.get('elapsed')}   eta this run: {s.get('eta')}")
    if s.get("evals"):
        print("\nper-epoch dev metrics:")
        import pandas as pd
        df = pd.DataFrame(s["evals"])
        cols = [c for c in ["epoch", "eval_loss", "eval_mse", "eval_qwk", "eval_spearman",
                            "eval_mae_score4"] if c in df.columns]
        print(df[cols].round(4).to_string(index=False))
    if s.get("best_epoch") is not None:
        print(f"\nbest epoch so far: {s['best_epoch']} (eval_loss {s['best_eval_loss']:.4f})")
    if s.get("error"):
        print(f"\nERROR: {s['error']}")
    if s.get("comparison"):
        print("\nfinal comparison:")
        import pandas as pd
        print(pd.DataFrame(s["comparison"]).to_string())


# ----------------------------------------------------------------------------- main
def main(resume: bool):
    import numpy as np
    import pandas as pd
    import torch
    import datasets
    from transformers import (
        Trainer, TrainingArguments, DataCollatorWithPadding, AutoTokenizer,
        AutoModelForSequenceClassification, EarlyStoppingCallback, TrainerCallback,
    )
    from sklearn import metrics
    from scipy import stats

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", stream=sys.stdout)
    log = logging.getLogger("4.2")
    torch.set_float32_matmul_precision("high")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        write_status(phase="failed", error="CUDA not available -- start a GPU instance")
        sys.exit("CUDA not available. Start a GPU instance.")
    log.info("CUDA ok: %s", torch.cuda.get_device_name(0))
    write_status(phase="loading data", pid=os.getpid(), started_at=datetime.now().isoformat(timespec="seconds"),
                 evals=[], error=None)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ---- data
    raw = pd.read_csv(MULTIRC_PATH)
    aug_cols = [c for c in ["misspelled", "paraphrased", "capitalization_change", "date_reformatted", "numeric_words"] if c in raw.columns]
    log.info("augmented rows per split:\n%s", raw.groupby("split")[aug_cols].sum().assign(total=raw["split"].value_counts()))
    multirc_df = (
        raw[["split", "passage", "question", "answer", "response", "gpt5_score"]]
        .dropna(subset=["response", "passage", "question", "answer"])
        .rename(columns={"gpt5_score": "label"}).reset_index(names="id")
    )
    test_df = (
        pd.read_csv(TEST_DATA_PATH)[["chunk_text", "question", "answer", "response", "human_score"]]
        .rename(columns={"human_score": "label", "chunk_text": "passage"}).reset_index(names="id")
    )
    log.info("label distribution per split (before downsampling):\n%s",
             pd.crosstab(multirc_df["split"], multirc_df["label"]))

    # ---- downsample score=1 in train to the score=3 count (weighted recipe only).
    # The target is recomputed from the AUGMENTED train split: paraphrases change the class counts.
    train_full = multirc_df.query("split == 'train'")
    if LOSS == "weighted":
        n_target = int((train_full["label"] == 3).sum())
        score1 = train_full[train_full["label"] == 1]
        n_keep = min(n_target, len(score1))
        score1_kept = score1.sample(n=n_keep, random_state=SEED)
        train_df = (pd.concat([train_full[train_full["label"] != 1], score1_kept])
                    .sample(frac=1, random_state=SEED).reset_index(drop=True))
        log.info("score=3 rows in train: %d | score=1: %d -> %d | train: %d -> %d",
                 n_target, len(score1), n_keep, len(train_full), len(train_df))
    else:
        train_df = train_full.sample(frac=1, random_state=SEED).reset_index(drop=True)
        log.info("plain loss: no downsampling, train rows = %d", len(train_df))
    log.info("train label distribution after downsampling:\n%s",
             train_df["label"].value_counts().sort_index().to_string())
    train_df[["id"]].to_csv(OUTPUT_DIR / "train_ids.csv", index=False)

    # ---- class weights: 1/sqrt(p) normalised to mean 1 over rows; all ones for the plain recipe
    counts = train_df["label"].value_counts().sort_index()
    freq = counts / counts.sum()
    if LOSS == "weighted":
        raw_w = 1.0 / np.sqrt(freq)
        class_weights = raw_w * (counts.sum() / (counts * raw_w).sum())
    else:
        class_weights = pd.Series(1.0, index=counts.index)
    log.info("class weights:\n%s", pd.DataFrame({"n": counts, "share": freq.round(3),
                                                  "weight": class_weights.round(3)}).to_string())
    json.dump({int(k): float(v) for k, v in class_weights.items()},
              open(OUTPUT_DIR / "class_weights.json", "w"), indent=1)
    CLASS_WEIGHTS = torch.tensor(class_weights.values, dtype=torch.float32)
    write_status(class_weights={int(k): round(float(v), 4) for k, v in class_weights.items()},
                 train_rows=len(train_df))

    dd = datasets.DatasetDict({
        "train": datasets.Dataset.from_pandas(train_df.drop(columns="split"), preserve_index=False),
        "dev": datasets.Dataset.from_pandas(multirc_df.query("split == 'dev'").drop(columns="split"),
                                            preserve_index=False),
        "test": datasets.Dataset.from_pandas(multirc_df.query("split == 'test'").drop(columns="split"),
                                             preserve_index=False),
        "authentic_test": datasets.Dataset.from_pandas(test_df),
    })

    def preprocess_function(example):
        input_str = "\n\n\n".join([
            f"Passage: {example['passage']}",
            f"Question: {example['question']}",
            f"Reference Answer: {example['answer']}",
            f"Student Response: {example['response']}",
        ])
        return tokenizer(input_str)

    write_status(phase="tokenizing")
    dd = dd.map(preprocess_function, batched=False,
                remove_columns=["id", "passage", "question", "response", "answer"])
    new_features = dd["train"].features.copy()
    new_features["label"] = datasets.Value("float32")
    dd = dd.cast(new_features)

    # ---- model / metrics
    def model_init():
        return AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        preds = np.asarray(preds).squeeze()
        d = {
            "mse": metrics.mean_squared_error(labels, preds),
            "rmse": metrics.root_mean_squared_error(labels, preds),
            "mae": metrics.mean_absolute_error(labels, preds),
            "r2": metrics.r2_score(labels, preds),
        }
        preds_int = np.clip(np.round(preds).astype(int), 1, 4)
        labels_int = np.round(labels).astype(int)
        d["qwk"] = metrics.cohen_kappa_score(labels_int, preds_int, weights="quadratic")
        d["spearman"] = stats.spearmanr(labels_int, preds_int).statistic
        for k in (1, 2, 3, 4):
            m = labels_int == k
            if m.any():
                d[f"mae_score{k}"] = float(np.abs(preds[m] - labels[m]).mean())
        return d

    class WeightedMSETrainer(Trainer):
        def __init__(self, *a, class_weights=None, **kw):
            super().__init__(*a, **kw)
            self.class_weights = class_weights

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            preds = outputs.logits.squeeze(-1)
            idx = (labels.round().long() - 1).clamp(0, 3)
            w = self.class_weights.to(preds.device)[idx]
            loss = (w * (preds - labels.float()) ** 2).mean()
            return (loss, outputs) if return_outputs else loss

    class StatusCallback(TrainerCallback):
        """Mirrors what the notebook progress bar would show into the log and status.json."""
        def __init__(self):
            self.t0 = time.time()
            self.best = (None, float("inf"))

        def on_train_begin(self, args, state, control, **kw):
            write_status(phase="training", max_steps=state.max_steps, step=state.global_step, epoch=0.0)
            log.info("training: %d steps over up to %d epochs", state.max_steps, EPOCHS)

        def on_log(self, args, state, control, logs=None, **kw):
            if logs and "loss" in logs:
                el = time.time() - self.t0
                done = max(state.global_step, 1)
                eta = timedelta(seconds=int(el / done * (state.max_steps - done)))
                log.info("step %d/%d  epoch %.2f  loss %.4f  lr %.2e  elapsed %s  eta %s",
                         state.global_step, state.max_steps, state.epoch, logs["loss"],
                         logs.get("learning_rate", 0), timedelta(seconds=int(el)), eta)
                write_status(step=state.global_step, max_steps=state.max_steps, epoch=state.epoch,
                             train_loss=round(logs["loss"], 4), elapsed=str(timedelta(seconds=int(el))),
                             eta=str(eta))

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            if not metrics or "eval_loss" not in metrics:
                return
            row = {"epoch": round(state.epoch, 2), **{k: round(float(v), 4) for k, v in metrics.items()
                                                       if isinstance(v, (int, float))}}
            cur = json.load(open(STATUS_PATH))
            evals = [e for e in cur.get("evals", []) if e["epoch"] != row["epoch"]] + [row]
            if metrics["eval_loss"] < self.best[1]:
                self.best = (row["epoch"], metrics["eval_loss"])
            log.info("EVAL epoch %.2f  loss %.4f  mse %.4f  qwk %.4f  spearman %.4f  mae_score4 %.4f",
                     state.epoch, metrics["eval_loss"], metrics["eval_mse"], metrics["eval_qwk"],
                     metrics["eval_spearman"], metrics.get("eval_mae_score4", float("nan")))
            write_status(evals=evals, best_epoch=self.best[0], best_eval_loss=self.best[1])

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR), bf16=True, optim="adamw_torch_fused",
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH,
        learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, num_train_epochs=EPOCHS,
        logging_steps=LOGGING_STEPS,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        seed=SEED, log_level="error", disable_tqdm=True, report_to="none",
    )
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest")
    trainer = WeightedMSETrainer(
        model_init=model_init, args=training_args, data_collator=data_collator,
        train_dataset=dd["train"], eval_dataset=dd["dev"], compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE), StatusCallback()],
        class_weights=CLASS_WEIGHTS,
    )

    try:
        ckpts = sorted(OUTPUT_DIR.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if resume and ckpts:
            log.info("resuming from %s", ckpts[-1])
            trainer.train(resume_from_checkpoint=str(ckpts[-1]))
        else:
            trainer.train()

        write_status(phase="saving")
        trainer.save_model(str(OUTPUT_DIR))
        pd.DataFrame(trainer.state.log_history).to_csv(OUTPUT_DIR / "log_history.csv", index=False)

        # ---- evaluate + compare against 4.1
        write_status(phase="evaluating")

        def evaluate_model(tr, name):
            rows = {}
            for split in ("test", "authentic_test"):
                m = tr.evaluate(dd[split], metric_key_prefix=split)
                rows[split] = {k.replace(f"{split}_", ""): v for k, v in m.items() if isinstance(v, float)}
            out = pd.DataFrame(rows).T
            out.insert(0, "model", name)
            return out

        new_results = evaluate_model(trainer, f"4.3 augmented {LOSS}")
        parts = []
        eval_args = TrainingArguments(output_dir="../../results/_eval_tmp", per_device_eval_batch_size=BATCH,
                                      bf16=True, report_to="none", log_level="error", disable_tqdm=True)
        for name, ckpt in COMPARE_CKPTS.items():
            if not ckpt.exists():
                log.warning("skipping comparison with %s: %s not found", name, ckpt)
                continue
            m = AutoModelForSequenceClassification.from_pretrained(str(ckpt), num_labels=1)
            parts.append(evaluate_model(Trainer(model=m, args=eval_args, data_collator=data_collator,
                                                compute_metrics=compute_metrics), name))
            del m
            torch.cuda.empty_cache()
        cols = ["model", "mse", "rmse", "mae", "r2", "qwk", "spearman",
                "mae_score1", "mae_score2", "mae_score3", "mae_score4"]
        comparison = pd.concat(parts + [new_results]).sort_index(kind="stable")
        comparison = comparison[[c for c in cols if c in comparison.columns]].round(4)
        comparison.to_csv(OUTPUT_DIR / "comparison.csv")
        log.info("FINAL comparison:\n%s", comparison.to_string())
        write_status(phase="done", comparison=json.loads(comparison.reset_index().to_json(orient="records")))
    except Exception as e:
        log.exception("run failed")
        write_status(phase="failed", error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", choices=["plain", "weighted"], required=True,
                    help="plain = 4.1 recipe (no downsampling, MSE); weighted = 4.2 recipe")
    ap.add_argument("--status", action="store_true", help="print progress summary and exit")
    ap.add_argument("--resume", action="store_true", help="resume from the last epoch checkpoint")
    a = ap.parse_args()
    LOSS = a.loss
    OUTPUT_DIR = Path(f"../../results/modernbert_augmented_{LOSS}")
    STATUS_PATH = OUTPUT_DIR / "status.json"
    if a.status:
        show_status()
    else:
        main(resume=a.resume)
