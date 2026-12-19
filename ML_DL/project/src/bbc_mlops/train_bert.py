"""Standalone Hydra-configured BERT fine-tuning experiment logged to MLflow.

BERT fine-tuning is intentionally kept outside the fast `dvc repro` DAG because:
1. Fine-tuning ~110M parameters requires GPU acceleration and ~440 MB of weights.
2. Keeping weights out of the DVC remote ensures the submission archive stays lightweight
   and reproducible on CPU-only grading machines.
3. Results are still fully reproducible via Hydra (`conf/model/bert.yaml`), evaluated on the
   exact same DVC-versioned `data/processed/` split, and logged to MLflow with `git_sha`
   and `data_hash` tags.
"""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path
from typing import Any

import hydra
import mlflow
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from bbc_mlops.plotting import plot_confusion_matrix, plot_training_curves
from bbc_mlops.tracking import build_traceability_tags, data_hash, flatten, setup_mlflow
from bbc_mlops.train import compute_classification_metrics
from bbc_mlops.utils import (
    CONF_DIR,
    ensure_dir,
    load_json,
    save_json,
    save_resolved_config,
    set_global_seed,
)

logger = logging.getLogger(__name__)


class NewsTextDataset(Dataset):
    """PyTorch Dataset wrapping raw BBC news articles and integer labels for BERT."""

    def __init__(self, texts: list[str], labels: np.ndarray, tokenizer: Any, max_length: int) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def run_bert_experiment(cfg: DictConfig) -> dict[str, Any]:
    """Fine-tune BERT on the exact same train/test split and record results in MLflow."""
    t0 = time.perf_counter()
    seed = int(cfg.seed)
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processed_dir = Path(cfg.data.processed_dir)
    metrics_dir = ensure_dir(cfg.paths.metrics_dir)
    figures_dir = ensure_dir(cfg.paths.figures_dir)
    bert_report_dir = ensure_dir(Path(cfg.paths.reports_dir) / "bert")

    label_meta = load_json(processed_dir / "label_mapping.json")
    id_to_label = {int(k): v for k, v in label_meta["id_to_label"].items()}
    class_names = [id_to_label[i] for i in range(len(id_to_label))]

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    # BERT uses raw natural-language text (punctuation/casing cues help pretrained WordPiece)
    text_col = str(cfg.data.text_col)
    all_train_texts = train_df[text_col].fillna("").astype(str).tolist()
    all_train_labels = train_df["label_id"].to_numpy(dtype=np.int64)
    test_texts = test_df[text_col].fillna("").astype(str).tolist()
    y_test = test_df["label_id"].to_numpy(dtype=np.int64)

    idx_all = np.arange(len(all_train_texts))
    tr_idx, val_idx = train_test_split(
        idx_all,
        test_size=float(cfg.model.val_split),
        random_state=seed,
        stratify=all_train_labels,
    )
    tr_texts = [all_train_texts[i] for i in tr_idx]
    val_texts = [all_train_texts[i] for i in val_idx]
    y_tr = all_train_labels[tr_idx]
    y_val = all_train_labels[val_idx]

    pretrained_name = str(cfg.model.pretrained_model)
    max_length = int(cfg.model.max_length)
    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained_name,
        num_labels=len(class_names),
    ).to(device)

    tr_ds = NewsTextDataset(tr_texts, y_tr, tokenizer, max_length)
    val_ds = NewsTextDataset(val_texts, y_val, tokenizer, max_length)
    te_ds = NewsTextDataset(test_texts, y_test, tokenizer, max_length)

    gen = torch.Generator()
    gen.manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=int(cfg.model.batch_size), shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=int(cfg.model.eval_batch_size), shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=int(cfg.model.eval_batch_size), shuffle=False)

    epochs = int(cfg.model.epochs)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.model.learning_rate),
        weight_decay=float(cfg.model.weight_decay),
    )
    total_steps = len(tr_loader) * epochs
    warmup_steps = int(total_steps * float(cfg.model.warmup_ratio))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    resolved_cfg_path = save_resolved_config(cfg, bert_report_dir / "resolved_config.yaml")
    active_uri, used_fallback = setup_mlflow(cfg)
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(config_dict, dict)

    tags = build_traceability_tags(
        cfg,
        stage="train_bert",
        used_fallback=used_fallback,
        extra={
            "pretrained_model": pretrained_name,
            "device": str(device),
            "weights_in_dvc": "false",
            "data_rows": label_meta.get("n_total", "unknown"),
        },
    )

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    with mlflow.start_run(run_name=f"bert_{pretrained_name}") as run:
        mlflow.set_tags(tags)
        mlflow.log_params(flatten(config_dict))
        mlflow.log_artifact(str(resolved_cfg_path), artifact_path="hydra")

        for epoch in range(1, epochs + 1):
            model.train()
            tr_loss_sum = 0.0
            tr_preds: list[int] = []
            tr_targets: list[int] = []

            for batch in tr_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                optimizer.zero_grad()
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                tr_loss_sum += float(loss.item()) * len(labels)
                tr_preds.extend(outputs.logits.argmax(dim=-1).detach().cpu().tolist())
                tr_targets.extend(labels.cpu().tolist())

            train_loss = tr_loss_sum / len(tr_targets)
            train_acc = float(accuracy_score(tr_targets, tr_preds))

            model.eval()
            val_loss_sum = 0.0
            val_preds: list[int] = []
            val_targets: list[int] = []
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    val_loss_sum += float(outputs.loss.item()) * len(labels)
                    val_preds.extend(outputs.logits.argmax(dim=-1).cpu().tolist())
                    val_targets.extend(labels.cpu().tolist())

            val_loss = val_loss_sum / len(val_targets)
            val_acc = float(accuracy_score(val_targets, val_preds))

            history["train_loss"].append(round(train_loss, 5))
            history["val_loss"].append(round(val_loss, 5))
            history["train_acc"].append(round(train_acc, 5))
            history["val_acc"].append(round(val_acc, 5))

            mlflow.log_metrics(
                {
                    "epoch_train_loss": train_loss,
                    "epoch_val_loss": val_loss,
                    "epoch_train_acc": train_acc,
                    "epoch_val_acc": val_acc,
                },
                step=epoch,
            )
            logger.info(
                "BERT Epoch %d/%d | train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f",
                epoch,
                epochs,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        proba_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for batch in te_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                proba_chunks.append(probs)

        y_proba = np.vstack(proba_chunks)
        y_pred = y_proba.argmax(axis=1)
        train_seconds = time.perf_counter() - t0

        metrics, cls_report = compute_classification_metrics(y_test, y_pred, class_names)
        metrics["best_epoch"] = float(best_epoch)
        metrics["best_val_acc"] = float(best_val_acc)
        metrics["best_val_loss"] = float(best_val_loss)
        metrics["train_seconds"] = round(float(train_seconds), 3)

        pred_df = pd.DataFrame(
            {
                "y_true": y_test.astype(int),
                "y_pred": y_pred.astype(int),
                "y_true_label": [id_to_label[int(i)] for i in y_test],
                "y_pred_label": [id_to_label[int(i)] for i in y_pred],
                "confidence": y_proba.max(axis=1).astype(float),
            }
        )
        pred_df.to_parquet(bert_report_dir / "predictions.parquet", index=False)

        cm_path = plot_confusion_matrix(
            y_true=y_test,
            y_pred=y_pred,
            class_names=class_names,
            title=f"Confusion Matrix — Fine-tuned BERT ({pretrained_name})",
            save_path=figures_dir / "confusion_matrix_bert.png",
        )
        curve_path = plot_training_curves(
            history,
            title=f"Fine-tuned BERT ({pretrained_name}) Learning Curves",
            save_path=figures_dir / "training_curves_bert.png",
        )
        report_path = save_json(cls_report, bert_report_dir / "classification_report.json")
        save_json(history, bert_report_dir / "history.json")

        if bool(cfg.model.save_weights):
            weights_dir = ensure_dir(Path(cfg.paths.models_dir) / "bert")
            model.save_pretrained(weights_dir)
            tokenizer.save_pretrained(weights_dir)

        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(cm_path), artifact_path="plots")
        mlflow.log_artifact(str(curve_path), artifact_path="plots")
        mlflow.log_artifact(str(report_path), artifact_path="reports")

        payload = {
            "model": "bert",
            "pretrained_model": pretrained_name,
            "accuracy": round(metrics["accuracy"], 5),
            "macro_f1": round(metrics["macro_f1"], 5),
            "weighted_f1": round(metrics["weighted_f1"], 5),
            "macro_precision": round(metrics["macro_precision"], 5),
            "macro_recall": round(metrics["macro_recall"], 5),
            "best_epoch": int(best_epoch),
            "best_val_acc": round(best_val_acc, 5),
            "train_seconds": metrics["train_seconds"],
            "device": str(device),
            "data_hash": data_hash(cfg.data.raw_path),
            "git_sha": tags["git_sha"],
            "mlflow_run_id": run.info.run_id,
            "mlflow_tracking_uri": active_uri,
            "mlflow_fallback": used_fallback,
        }
        save_json(payload, metrics_dir / "bert.json")
        return payload


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint for BERT fine-tuning (`python -m bbc_mlops.train_bert model=bert`)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    if str(cfg.model.name) != "bert":
        raise ValueError("Run with `model=bert`, e.g. `python -m bbc_mlops.train_bert model=bert`.")
    result = run_bert_experiment(cfg)
    logger.info(
        "BERT fine-tuning complete | accuracy=%.4f | macro_f1=%.4f | time=%.1fs | run=%s",
        result["accuracy"],
        result["macro_f1"],
        result["train_seconds"],
        result["mlflow_run_id"],
    )


if __name__ == "__main__":
    main()
