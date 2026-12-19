"""TF-IDF feature extraction stage for classical ML classifiers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import hydra
import joblib
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline

from bbc_mlops.utils import CONF_DIR, ensure_dir, save_json, set_global_seed

logger = logging.getLogger(__name__)


def build_tfidf_pipeline(feat_cfg: DictConfig) -> Pipeline:
    """Instantiate a CountVectorizer + TfidfTransformer pipeline from Hydra config."""
    ngram_range = (int(feat_cfg.ngram_min), int(feat_cfg.ngram_max))
    max_features = None if feat_cfg.max_features is None else int(feat_cfg.max_features)
    return Pipeline(
        steps=[
            (
                "count",
                CountVectorizer(
                    ngram_range=ngram_range,
                    max_features=max_features,
                    min_df=feat_cfg.min_df,
                    max_df=feat_cfg.max_df,
                ),
            ),
            (
                "tfidf",
                TfidfTransformer(
                    norm=str(feat_cfg.norm),
                    sublinear_tf=bool(feat_cfg.sublinear_tf),
                ),
            ),
        ]
    )


def run_features(cfg: DictConfig) -> dict[str, Any]:
    """Fit TF-IDF strictly on training split, transform train/test, and persist feature artifacts."""
    set_global_seed(int(cfg.seed))

    processed_dir = Path(cfg.data.processed_dir)
    features_dir = ensure_dir(cfg.data.features_dir)

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    tfidf_pipe = build_tfidf_pipeline(cfg.features)
    X_train = tfidf_pipe.fit_transform(train_df["clean_text"].fillna(""))
    X_test = tfidf_pipe.transform(test_df["clean_text"].fillna(""))

    y_train = train_df["label_id"].to_numpy(dtype=np.int64)
    y_test = test_df["label_id"].to_numpy(dtype=np.int64)

    sparse.save_npz(features_dir / "X_train.npz", X_train)
    sparse.save_npz(features_dir / "X_test.npz", X_test)
    np.save(features_dir / "y_train.npy", y_train)
    np.save(features_dir / "y_test.npy", y_test)
    joblib.dump(tfidf_pipe, features_dir / "tfidf_pipeline.joblib")

    stats: dict[str, Any] = {
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "ngram_range": [int(cfg.features.ngram_min), int(cfg.features.ngram_max)],
        "norm": str(cfg.features.norm),
        "sublinear_tf": bool(cfg.features.sublinear_tf),
        "train_nnz": int(X_train.nnz),
        "test_nnz": int(X_test.nnz),
    }
    save_json(stats, features_dir / "feature_stats.json")
    return stats


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint for the DVC `features` stage."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    stats = run_features(cfg)
    logger.info(
        "Extracted TF-IDF features: X_train=(%d, %d), X_test=(%d, %d)",
        stats["n_train"],
        stats["n_features"],
        stats["n_test"],
        stats["n_features"],
    )


if __name__ == "__main__":
    main()
