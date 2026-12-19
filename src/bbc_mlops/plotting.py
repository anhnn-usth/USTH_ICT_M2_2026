"""Publication-quality matplotlib/seaborn visualizations for evaluation and MLflow logging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from wordcloud import WordCloud


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    title: str,
    save_path: str | Path,
) -> Path:
    """Save a crisp confusion matrix showing raw counts and row-normalized recall percentages."""
    target = Path(save_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    sns.heatmap(
        cm_pct * 100.0,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar_kws={"label": "Row Recall (%)"},
        xticklabels=[c.capitalize() for c in class_names],
        yticklabels=[c.capitalize() for c in class_names],
        linewidths=0.6,
        linecolor="#e5e7eb",
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_training_curves(
    history: dict[str, list[float]],
    title: str,
    save_path: str | Path,
) -> Path:
    """Plot side-by-side training/validation accuracy and loss curves."""
    target = Path(save_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    ax1.plot(epochs, history["train_acc"], "o-", label="Train Accuracy", color="#2563eb", lw=2)
    ax1.plot(epochs, history["val_acc"], "s-", label="Validation Accuracy", color="#16a34a", lw=2)
    ax1.set_title("Accuracy", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0.0, 1.03)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(epochs, history["train_loss"], "o-", label="Train Loss", color="#dc2626", lw=2)
    ax2.plot(epochs, history["val_loss"], "s-", label="Validation Loss", color="#ea580c", lw=2)
    ax2.set_title("Cross-Entropy Loss", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_wordclouds(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    class_names: list[str],
    save_path: str | Path,
    seed: int = 42,
) -> Path:
    """Generate a 5-category word cloud grid from preprocessed training articles."""
    target = Path(save_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    colormaps = ["Blues", "Purples", "Reds", "Greens", "Oranges"]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    axes_flat = axes.flatten()

    for idx, cls_name in enumerate(class_names):
        subset = df[df[label_col] == cls_name][text_col].dropna().astype(str)
        corpus = " ".join(subset.tolist())
        wc = WordCloud(
            width=640,
            height=380,
            max_words=80,
            background_color="white",
            colormap=colormaps[idx % len(colormaps)],
            random_state=seed,
            collocations=False,
        ).generate(corpus if corpus.strip() else cls_name)

        ax = axes_flat[idx]
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(
            f"{cls_name.capitalize()} (n={len(subset)})",
            fontsize=12.5,
            fontweight="bold",
            pad=8,
        )
        ax.axis("off")

    # Hide unused 6th subplot and put legend note
    axes_flat[-1].axis("off")
    axes_flat[-1].text(
        0.5,
        0.5,
        "BBC News Corpus\nTop Frequent Tokens per Category\n(Post-Cleaning Training Split)",
        ha="center",
        va="center",
        fontsize=12,
        color="#374151",
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f3f4f6", "edgecolor": "#d1d5db"},
    )

    fig.suptitle("Category Word Clouds — BBC News Training Corpus", fontsize=14.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_model_comparison(
    rows: list[dict[str, Any]],
    save_path: str | Path,
) -> Path:
    """Create a grouped bar chart comparing Test Accuracy and Macro F1 across all models."""
    target = Path(save_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    x = np.arange(len(df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    bars_acc = ax.bar(
        x - width / 2,
        df["accuracy"] * 100.0,
        width,
        label="Test Accuracy (%)",
        color="#2563eb",
        edgecolor="#1e3a8a",
        linewidth=0.7,
    )
    bars_f1 = ax.bar(
        x + width / 2,
        df["macro_f1"] * 100.0,
        width,
        label="Macro F1 (%)",
        color="#10b981",
        edgecolor="#065f46",
        linewidth=0.7,
    )

    for bars in (bars_acc, bars_f1):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    min_val = max(80.0, float(min(df["accuracy"].min(), df["macro_f1"].min()) * 100.0) - 5.0)
    ax.set_ylim(min_val, 101.8)
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Model Performance Comparison on BBC News Test Set", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df["display_name"], fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return target
