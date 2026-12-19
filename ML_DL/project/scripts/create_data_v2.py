"""Create dataset v2 by removing exact duplicate texts from BBC News raw CSV.

Eliminates the 99 duplicated articles present in data-v1 (2,225 -> 2,126 unique texts),
which otherwise cause train/test leakage under random stratified splitting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def deduplicate_bbc_csv(csv_path: Path) -> tuple[int, int]:
    """Deduplicate articles on stripped text while preserving original row order."""
    df = pd.read_csv(csv_path, encoding="utf-8")
    n_before = len(df)
    df["_norm_text"] = df["text"].astype(str).str.strip()
    dedup_df = df.drop_duplicates(subset=["_norm_text"], keep="first").drop(columns=["_norm_text"])
    dedup_df = dedup_df.reset_index(drop=True)
    dedup_df.to_csv(csv_path, index=False, encoding="utf-8")
    return n_before, len(dedup_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deduplicated BBC News dataset v2.")
    parser.add_argument("--path", type=Path, default=Path("data/raw/bbc-text.csv"))
    args = parser.parse_args()
    before, after = deduplicate_bbc_csv(args.path)
    print(f"Deduplicated {args.path}: {before} -> {after} rows ({before - after} duplicates removed)")


if __name__ == "__main__":
    main()
