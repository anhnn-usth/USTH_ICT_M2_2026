"""Hydra-configured model training stage with MLflow tracking (with local fallback).

Supports both direct CLI invocation and Hydra sweeps:
    python src/bbc_mlops/train.py model=logreg model.C=2
    python -m bbc_mlops.train --multirun model=logreg model.C=0.5,1.0,2.0,5.0
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import hydra
import joblib
import mlflow
import mlflow.pytorch
import mlflow.sklearn
import numpy as np
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from bbc_mlops.models import build_logreg, build_naive_bayes, train_lstm_classifier
from bbc_mlops.plotting import plot_confusion_matrix, plot_training_curves
from bbc_mlops.tracking import build_traceability_tags, data_hash, flatten, setup_mlflow
from bbc_mlops.utils import (
    CONF_DIR,
    ensure_dir,
    load_json,
    save_json,
    save_resolved_config,
    set_global_seed,
)

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute core multi-class metrics and per-class report dictionary."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    cls_report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    for cls_name in class_names:
        metrics[f"f1_{cls_name}"] = float(cls_report[cls_name]["f1-score"])
    return metrics, cls_report


def train_and_log(cfg: DictConfig) -> dict[str, Any]:
    """Train the configured model, persist artifacts & Hydra config, and log run to MLflow."""
    seed = int(cfg.seed)
    set_global_seed(seed)

    model_name = str(cfg.model.name)
    processed_dir = Path(cfg.data.processed_dir)
    features_dir = Path(cfg.data.features_dir)
    model_dir = ensure_dir(Path(cfg.paths.models_dir) / model_name)
    metrics_dir = ensure_dir(cfg.paths.metrics_dir)

    label_meta = load_json(processed_dir / "label_mapping.json")
    id_to_label = {int(k): v for k, v in label_meta["id_to_label"].items()}
    class_names = [id_to_label[i] for i in range(len(id_to_label))]

    # Save exact resolved Hydra configuration alongside model outputs (and in Hydra output dir)
    resolved_cfg_path = save_resolved_config(cfg, model_dir / "resolved_config.yaml")
    hydra_out_dir = None
    try:
        hydra_out_dir = Path(HydraConfig.get().runtime.output_dir)
        save_resolved_config(cfg, hydra_out_dir / "resolved_config.yaml")
    except Exception:
        pass

    active_uri, used_fallback = setup_mlflow(cfg)
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(config_dict, dict)

    run_name = f"{model_name}_{label_meta.get('preprocessing', cfg.preprocessing.name)}"
    tags = build_traceability_tags(
        cfg,
        stage=f"train@{model_name}",
        used_fallback=used_fallback,
        extra={
            "preprocessing": label_meta.get("preprocessing", str(cfg.preprocessing.name)),
            "data_rows": label_meta.get("n_total", "unknown"),
            "hydra_output_dir": str(hydra_out_dir) if hydra_out_dir else "none",
        },
    )

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(flatten(config_dict))
        mlflow.log_artifact(str(resolved_cfg_path), artifact_path="hydra")

        if model_name in ("logreg", "naive_bayes"):
            t0 = time.perf_counter()
            X_train = sparse.load_npz(features_dir / "X_train.npz")
            X_test = sparse.load_npz(features_dir / "X_test.npz")
            y_train = np.load(features_dir / "y_train.npy")
            y_test = np.load(features_dir / "y_test.npy")

            clf = (
                build_logreg(cfg.model, seed)
                if model_name == "logreg"
                else build_naive_bayes(cfg.model)
            )

            cv = StratifiedKFold(n_splits=int(cfg.model.cv_folds), shuffle=True, random_state=seed)
            cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            y_proba = clf.predict_proba(X_test)
            train_seconds = time.perf_counter() - t0

            metrics, cls_report = compute_classification_metrics(y_test, y_pred, class_names)
            metrics["cv_accuracy_mean"] = float(np.mean(cv_scores))
            metrics["cv_accuracy_std"] = float(np.std(cv_scores))
            metrics["train_seconds"] = round(float(train_seconds), 3)

            model_path = model_dir / "model.joblib"
            joblib.dump(clf, model_path)

            reg_name = (
                f"{cfg.mlflow.registered_model_name}-{model_name}"
                if bool(cfg.mlflow.register_best)
                else None
            )
            mlflow.sklearn.log_model(
                sk_model=clf,
                name="model",
                registered_model_name=reg_name,
            )

        elif model_name == "lstm":
            train_df = pd.read_parquet(processed_dir / "train.parquet")
            test_df = pd.read_parquet(processed_dir / "test.parquet")
            y_train = train_df["label_id"].to_numpy(dtype=np.int64)
            y_test = test_df["label_id"].to_numpy(dtype=np.int64)

            lstm_res = train_lstm_classifier(
                train_texts=train_df["clean_text"].fillna("").tolist(),
                y_train=y_train,
                test_texts=test_df["clean_text"].fillna("").tolist(),
                num_classes=len(class_names),
                model_cfg=cfg.model,
                seed=seed,
            )
            y_pred = lstm_res.y_pred
            y_proba = lstm_res.y_proba

            metrics, cls_report = compute_classification_metrics(y_test, y_pred, class_names)
            metrics["best_epoch"] = float(lstm_res.best_epoch)
            metrics["best_val_acc"] = float(lstm_res.best_val_acc)
            metrics["best_val_loss"] = float(lstm_res.best_val_loss)
            metrics["train_seconds"] = round(float(lstm_res.train_seconds), 3)

            # Log epoch-by-epoch learning curves to MLflow
            for ep_idx in range(len(lstm_res.history["train_loss"])):
                step = ep_idx + 1
                mlflow.log_metrics(
                    {
                        "epoch_train_loss": lstm_res.history["train_loss"][ep_idx],
                        "epoch_val_loss": lstm_res.history["val_loss"][ep_idx],
                        "epoch_train_acc": lstm_res.history["train_acc"][ep_idx],
                        "epoch_val_acc": lstm_res.history["val_acc"][ep_idx],
                    },
                    step=step,
                )

            torch.save(lstm_res.model.state_dict(), model_dir / "model.pt")
            save_json(lstm_res.vocab.to_dict(), model_dir / "vocab.json")
            save_json(lstm_res.arch_config, model_dir / "arch.json")
            save_json(lstm_res.history, model_dir / "history.json")

            curve_path = plot_training_curves(
                lstm_res.history,
                title=f"BiLSTM Learning Curves (hidden={cfg.model.hidden_dim}, emb={cfg.model.embed_dim})",
                save_path=model_dir / "training_curves.png",
            )
            mlflow.log_artifact(str(curve_path), artifact_path="plots")
            mlflow.log_artifact(str(model_dir / "vocab.json"), artifact_path="artifacts")
            mlflow.log_artifact(str(model_dir / "arch.json"), artifact_path="artifacts")
            mlflow.set_tag("device", lstm_res.device_used)

            reg_name = (
                f"{cfg.mlflow.registered_model_name}-{model_name}"
                if bool(cfg.mlflow.register_best)
                else None
            )
            sample_input = lstm_res.vocab.encode_batch(
                test_df["clean_text"].fillna("").head(2).tolist(),
                int(cfg.model.max_text_len),
            )
            mlflow.pytorch.log_model(
                pytorch_model=lstm_res.model,
                name="model",
                input_example=sample_input,
                serialization_format="pickle",
                registered_model_name=reg_name,
            )
        else:
            raise ValueError(
                f"Unknown model '{model_name}'. Expected 'logreg', 'naive_bayes', or 'lstm'."
            )

        # Save per-sample test predictions for evaluation & error analysis
        pred_df = pd.DataFrame(
            {
                "y_true": y_test.astype(int),
                "y_pred": y_pred.astype(int),
                "y_true_label": [id_to_label[int(i)] for i in y_test],
                "y_pred_label": [id_to_label[int(i)] for i in y_pred],
                "confidence": y_proba.max(axis=1).astype(float),
            }
        )
        pred_df.to_parquet(model_dir / "predictions.parquet", index=False)

        cm_path = plot_confusion_matrix(
            y_true=y_test,
            y_pred=y_pred,
            class_names=class_names,
            title=f"Confusion Matrix — {model_name.replace('_', ' ').title()}",
            save_path=model_dir / "confusion_matrix.png",
        )
        report_path = save_json(cls_report, model_dir / "classification_report.json")

        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(cm_path), artifact_path="plots")
        mlflow.log_artifact(str(report_path), artifact_path="reports")

        metrics_payload: dict[str, Any] = {
            "model": model_name,
            "accuracy": round(metrics["accuracy"], 5),
            "macro_f1": round(metrics["macro_f1"], 5),
            "weighted_f1": round(metrics["weighted_f1"], 5),
            "macro_precision": round(metrics["macro_precision"], 5),
            "macro_recall": round(metrics["macro_recall"], 5),
            "train_seconds": metrics["train_seconds"],
            "preprocessing": label_meta.get("preprocessing", str(cfg.preprocessing.name)),
            "data_hash": data_hash(cfg.data.raw_path),
            "git_sha": tags["git_sha"],
            "mlflow_run_id": run.info.run_id,
            "mlflow_tracking_uri": active_uri,
            "mlflow_fallback": used_fallback,
        }
        if "cv_accuracy_mean" in metrics:
            metrics_payload["cv_accuracy_mean"] = round(metrics["cv_accuracy_mean"], 5)
            metrics_payload["cv_accuracy_std"] = round(metrics["cv_accuracy_std"], 5)
        if "best_epoch" in metrics:
            metrics_payload["best_epoch"] = int(metrics["best_epoch"])
            metrics_payload["best_val_acc"] = round(metrics["best_val_acc"], 5)

        save_json(metrics_payload, metrics_dir / f"{model_name}.json")
        if hydra_out_dir is not None:
            save_json(metrics_payload, hydra_out_dir / "metrics.json")

        return metrics_payload


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra CLI entrypoint for model training."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    result = train_and_log(cfg)
    logger.info(
        "Trained %s | accuracy=%.4f | macro_f1=%.4f | time=%.2fs | mlflow_run=%s",
        result["model"],
        result["accuracy"],
        result["macro_f1"],
        result["train_seconds"],
        result["mlflow_run_id"],
    )


if __name__ == "__main__":
    main()
