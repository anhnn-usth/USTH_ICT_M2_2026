"""Evaluation stage: aggregates metrics, plots, confusion matrices, word clouds, and error analysis."""

from __future__ import annotations

import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import hydra
import mlflow
import pandas as pd
from omegaconf import DictConfig

from bbc_mlops.plotting import plot_confusion_matrix, plot_model_comparison, plot_wordclouds
from bbc_mlops.tracking import build_traceability_tags, data_hash, setup_mlflow
from bbc_mlops.utils import CONF_DIR, ensure_dir, load_json, save_json

logger = logging.getLogger(__name__)

DISPLAY_NAMES = {
    "logreg": "Logistic Regression",
    "naive_bayes": "Multinomial NB",
    "lstm": "BiLSTM (1-layer)",
    "bert": "BERT (fine-tuned)",
}


def run_evaluation(cfg: DictConfig) -> dict[str, Any]:
    """Compare trained models, generate DVC plots & visual artifacts, and perform error analysis."""
    processed_dir = Path(cfg.data.processed_dir)
    models_dir = Path(cfg.paths.models_dir)
    metrics_dir = Path(cfg.paths.metrics_dir)
    figures_dir = ensure_dir(cfg.paths.figures_dir)
    plots_dir = ensure_dir(cfg.paths.plots_dir)

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    label_meta = load_json(processed_dir / "label_mapping.json")
    id_to_label = {int(k): v for k, v in label_meta["id_to_label"].items()}
    class_names = [id_to_label[i] for i in range(len(id_to_label))]

    # 1. Word clouds per category from preprocessed training corpus
    wc_path = plot_wordclouds(
        df=train_df,
        text_col="clean_text",
        label_col=str(cfg.data.label_col),
        class_names=class_names,
        save_path=figures_dir / "wordclouds.png",
        seed=int(cfg.seed),
    )

    pipeline_models = ["logreg", "naive_bayes", "lstm"]
    summary_rows: list[dict[str, Any]] = []
    error_analysis: dict[str, Any] = {"per_model": {}, "shared_errors": []}
    misclassified_sets: dict[str, set[int]] = {}

    for model_name in pipeline_models:
        m_file = metrics_dir / f"{model_name}.json"
        p_file = models_dir / model_name / "predictions.parquet"
        if not m_file.exists() or not p_file.exists():
            raise FileNotFoundError(f"Missing outputs for model '{model_name}': {m_file}, {p_file}")

        m_data = load_json(m_file)
        pred_df = pd.read_parquet(p_file)

        summary_rows.append(
            {
                "model": model_name,
                "display_name": DISPLAY_NAMES[model_name],
                "accuracy": float(m_data["accuracy"]),
                "macro_f1": float(m_data["macro_f1"]),
                "weighted_f1": float(m_data["weighted_f1"]),
                "macro_precision": float(m_data["macro_precision"]),
                "macro_recall": float(m_data["macro_recall"]),
                "train_seconds": float(m_data["train_seconds"]),
                "mlflow_run_id": str(m_data.get("mlflow_run_id", "")),
            }
        )

        # DVC plots CSV for confusion matrix
        cm_csv = pred_df[["y_true_label", "y_pred_label"]].rename(
            columns={"y_true_label": "actual", "y_pred_label": "predicted"}
        )
        cm_csv.to_csv(plots_dir / f"confusion_{model_name}.csv", index=False)

        # Copy/generate crisp figure into reports/figures/
        plot_confusion_matrix(
            y_true=pred_df["y_true"].to_numpy(),
            y_pred=pred_df["y_pred"].to_numpy(),
            class_names=class_names,
            title=f"Confusion Matrix — {DISPLAY_NAMES[model_name]}",
            save_path=figures_dir / f"confusion_matrix_{model_name}.png",
        )

        # Copy LSTM training curves into reports/figures/ if present
        curve_src = models_dir / model_name / "training_curves.png"
        if curve_src.exists():
            shutil.copy2(curve_src, figures_dir / f"training_curves_{model_name}.png")

        # Error analysis for this model
        wrong_mask = pred_df["y_true"] != pred_df["y_pred"]
        wrong_indices = pred_df.index[wrong_mask].tolist()
        misclassified_sets[model_name] = set(wrong_indices)

        pair_counts = Counter(
            f"{pred_df.loc[i, 'y_true_label']} -> {pred_df.loc[i, 'y_pred_label']}"
            for i in wrong_indices
        )
        examples = []
        for i in wrong_indices[:15]:
            raw_snippet = str(test_df.loc[i, str(cfg.data.text_col)])[:220].replace("\n", " ")
            examples.append(
                {
                    "test_idx": int(i),
                    "true_label": str(pred_df.loc[i, "y_true_label"]),
                    "pred_label": str(pred_df.loc[i, "y_pred_label"]),
                    "confidence": round(float(pred_df.loc[i, "confidence"]), 4),
                    "text_snippet": raw_snippet,
                }
            )
        error_analysis["per_model"][model_name] = {
            "n_errors": len(wrong_indices),
            "error_rate": round(len(wrong_indices) / len(pred_df), 5),
            "top_confusion_pairs": dict(pair_counts.most_common(10)),
            "sample_errors": examples,
        }

    # Optionally include standalone BERT metrics in comparison plots if already run
    bert_metrics_file = metrics_dir / "bert.json"
    all_rows_for_plot = list(summary_rows)
    if bert_metrics_file.exists():
        b_data = load_json(bert_metrics_file)
        if b_data.get("data_hash") == data_hash(cfg.data.raw_path):
            all_rows_for_plot.append(
                {
                    "model": "bert",
                    "display_name": DISPLAY_NAMES["bert"],
                    "accuracy": float(b_data["accuracy"]),
                    "macro_f1": float(b_data["macro_f1"]),
                    "weighted_f1": float(b_data["weighted_f1"]),
                    "macro_precision": float(b_data["macro_precision"]),
                    "macro_recall": float(b_data["macro_recall"]),
                    "train_seconds": float(b_data["train_seconds"]),
                    "mlflow_run_id": str(b_data.get("mlflow_run_id", "")),
                }
            )

    # Identify test articles misclassified by ALL three pipeline models
    if misclassified_sets:
        shared_ids = sorted(set.intersection(*misclassified_sets.values()))
        for idx in shared_ids[:15]:
            preds_by_model = {}
            for m in pipeline_models:
                pdf = pd.read_parquet(models_dir / m / "predictions.parquet")
                preds_by_model[m] = str(pdf.loc[idx, "y_pred_label"])
            error_analysis["shared_errors"].append(
                {
                    "test_idx": int(idx),
                    "true_label": str(test_df.loc[idx, str(cfg.data.label_col)]),
                    "predictions": preds_by_model,
                    "text_snippet": str(test_df.loc[idx, str(cfg.data.text_col)])[:240],
                }
            )

    # Save DVC plots table and comparative chart
    comp_df = pd.DataFrame(all_rows_for_plot)[
        ["model", "display_name", "accuracy", "macro_f1", "weighted_f1", "train_seconds"]
    ]
    comp_df.to_csv(plots_dir / "model_comparison.csv", index=False)
    comp_fig_path = plot_model_comparison(all_rows_for_plot, figures_dir / "model_comparison.png")

    best_pipeline = max(summary_rows, key=lambda r: (r["accuracy"], r["macro_f1"]))
    summary: dict[str, Any] = {
        "data_hash": data_hash(cfg.data.raw_path),
        "preprocessing": label_meta.get("preprocessing", str(cfg.preprocessing.name)),
        "n_train": int(label_meta["n_train"]),
        "n_test": int(label_meta["n_test"]),
        "best_model": best_pipeline["model"],
        "best_accuracy": round(best_pipeline["accuracy"], 5),
        "best_macro_f1": round(best_pipeline["macro_f1"], 5),
        "models": {r["model"]: r for r in all_rows_for_plot},
    }
    save_json(summary, cfg.paths.summary_metrics)
    save_json(error_analysis, cfg.paths.error_analysis)

    # Log consolidated evaluation summary & plots to MLflow
    _, used_fallback = setup_mlflow(cfg)
    tags = build_traceability_tags(
        cfg,
        stage="evaluate",
        used_fallback=used_fallback,
        extra={"best_model": best_pipeline["model"], "preprocessing": summary["preprocessing"]},
    )
    with mlflow.start_run(run_name=f"evaluate_{summary['preprocessing']}"):
        mlflow.set_tags(tags)
        mlflow.log_metrics(
            {
                "best_accuracy": summary["best_accuracy"],
                "best_macro_f1": summary["best_macro_f1"],
                **{f"{r['model']}_accuracy": r["accuracy"] for r in all_rows_for_plot},
                **{f"{r['model']}_macro_f1": r["macro_f1"] for r in all_rows_for_plot},
            }
        )
        mlflow.log_artifact(str(wc_path), artifact_path="evaluation")
        mlflow.log_artifact(str(comp_fig_path), artifact_path="evaluation")
        mlflow.log_artifact(str(cfg.paths.summary_metrics), artifact_path="evaluation")
        mlflow.log_artifact(str(cfg.paths.error_analysis), artifact_path="evaluation")

    return summary


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint for the DVC `evaluate` stage."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    summary = run_evaluation(cfg)
    logger.info(
        "Evaluation complete | best pipeline model=%s (accuracy=%.4f, macro_f1=%.4f)",
        summary["best_model"],
        summary["best_accuracy"],
        summary["best_macro_f1"],
    )


if __name__ == "__main__":
    main()
