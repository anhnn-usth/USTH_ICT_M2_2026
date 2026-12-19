"""Data cleaning, tokenization, normalization (lemmatization/stemming), and stratified splitting."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import hydra
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

from bbc_mlops.tracking import data_hash
from bbc_mlops.utils import CONF_DIR, ensure_dir, save_json, set_global_seed

logger = logging.getLogger(__name__)


def ensure_nltk_resources() -> None:
    """Verify required NLTK corpora are installed locally, downloading them only if missing."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


class TextPreprocessor:
    """Hydra-configurable text cleaning and normalization pipeline."""

    def __init__(self, prep_cfg: DictConfig) -> None:
        ensure_nltk_resources()
        self.lowercase = bool(prep_cfg.lowercase)
        self.remove_urls = bool(prep_cfg.remove_urls)
        self.keep_alphabetic_only = bool(prep_cfg.keep_alphabetic_only)
        self.remove_stopwords = bool(prep_cfg.remove_stopwords)
        self.min_token_length = int(prep_cfg.min_token_length)
        self.normalization = str(prep_cfg.normalization).lower()

        self.tokenizer = RegexpTokenizer(r"\w+")
        keep_words = set(prep_cfg.keep_negation_stopwords)
        self.stop_words = set(stopwords.words("english")) - keep_words

        if self.normalization == "lemmatize":
            self.lemmatizer = WordNetLemmatizer()
            self.stemmer = None
        elif self.normalization == "stem":
            self.lemmatizer = None
            self.stemmer = SnowballStemmer("english")
        elif self.normalization == "none":
            self.lemmatizer = None
            self.stemmer = None
        else:
            raise ValueError(
                f"Unsupported normalization mode '{self.normalization}'. "
                "Choose from: 'lemmatize', 'stem', 'none'."
            )

    def clean_one(self, text: str) -> str:
        """Apply configured cleaning, stopword filtering, and normalization to a single article."""
        s = "" if pd.isna(text) else str(text)
        s = s.replace("\n", " ").replace("\r", " ").strip()
        if self.lowercase:
            s = s.lower()
        if self.remove_urls:
            s = re.sub(r"https?://\S+|www\.\S+", " ", s)
        if self.keep_alphabetic_only:
            s = re.sub(r"[^a-zA-Z']", " ", s)
            s = re.sub(r"[^\x00-\x7F]+", "", s)

        tokens = self.tokenizer.tokenize(s)
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]
        if self.min_token_length > 1:
            tokens = [t for t in tokens if len(t) >= self.min_token_length]

        if self.lemmatizer is not None:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        elif self.stemmer is not None:
            tokens = [self.stemmer.stem(t) for t in tokens]

        return " ".join(tokens)


def run_prepare(cfg: DictConfig) -> dict[str, Any]:
    """Load raw BBC dataset, preprocess articles, perform stratified split, and persist outputs."""
    set_global_seed(int(cfg.seed))

    raw_path = Path(cfg.data.raw_path)
    processed_dir = ensure_dir(cfg.data.processed_dir)
    text_col = str(cfg.data.text_col)
    label_col = str(cfg.data.label_col)

    df = pd.read_csv(raw_path, encoding="utf-8")
    df[label_col] = df[label_col].astype(str).str.strip().str.lower()

    preprocessor = TextPreprocessor(cfg.preprocessing)
    df["clean_text"] = df[text_col].apply(preprocessor.clean_one)

    # Deterministic alphabetical class mapping (fixes uppercase bug in legacy Main_DL.py)
    classes = sorted(str(c) for c in cfg.data.valid_labels)
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    id_to_label = {str(idx): label for label, idx in label_to_id.items()}
    df["label_id"] = df[label_col].map(label_to_id).astype(int)

    stratify_col = df["label_id"] if bool(cfg.data.stratify) else None
    train_df, test_df = train_test_split(
        df[[text_col, "clean_text", label_col, "label_id"]],
        test_size=float(cfg.data.test_size),
        random_state=int(cfg.seed),
        stratify=stratify_col,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_path = processed_dir / "train.parquet"
    test_path = processed_dir / "test.parquet"
    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    # Measure potential train/test text overlap (critical diagnostic for data-v1 vs data-v2)
    train_texts = set(train_df[text_col])
    test_texts = set(test_df[text_col])
    overlap_unique = len(train_texts & test_texts)
    overlap_test_rows = int(test_df[text_col].isin(train_texts).sum())

    metadata: dict[str, Any] = {
        "data_hash": data_hash(raw_path),
        "preprocessing": str(cfg.preprocessing.name),
        "normalization": str(cfg.preprocessing.normalization),
        "seed": int(cfg.seed),
        "test_size": float(cfg.data.test_size),
        "stratify": bool(cfg.data.stratify),
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "n_total": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "train_test_overlap_unique_texts": int(overlap_unique),
        "train_test_overlap_test_rows": overlap_test_rows,
        "avg_clean_tokens_train": round(float(train_df["clean_text"].str.split().str.len().mean()), 2),
        "avg_clean_tokens_test": round(float(test_df["clean_text"].str.split().str.len().mean()), 2),
    }
    save_json(metadata, processed_dir / "label_mapping.json")
    return metadata


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint for the DVC `prepare` stage."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    metadata = run_prepare(cfg)
    logger.info(
        "Prepared dataset (%s): train=%d, test=%d, train/test text overlap=%d rows",
        metadata["preprocessing"],
        metadata["n_train"],
        metadata["n_test"],
        metadata["train_test_overlap_test_rows"],
    )


if __name__ == "__main__":
    main()
