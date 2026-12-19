"""Pandera-based data validation gate run prior to preprocessing and model training."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
import pandera.pandas as pa
from omegaconf import DictConfig

from bbc_mlops.tracking import data_hash
from bbc_mlops.utils import CONF_DIR, save_json

logger = logging.getLogger(__name__)


def build_raw_schema(cfg: DictConfig) -> pa.DataFrameSchema:
    """Construct the Pandera schema for the raw BBC News dataset from Hydra config."""
    text_col = str(cfg.data.text_col)
    label_col = str(cfg.data.label_col)
    valid_labels = list(cfg.data.valid_labels)
    min_len = int(cfg.validation.min_text_length)
    allow_nulls = bool(cfg.validation.allow_nulls)
    strict_labels = bool(cfg.validation.strict_labels)
    min_rows = int(cfg.validation.min_rows)

    text_checks = [
        pa.Check(
            lambda s: s.astype(str).str.strip().str.len() >= min_len,
            error=f"Text must have at least {min_len} non-whitespace characters",
            name="min_text_length",
        )
    ]

    label_checks = []
    if strict_labels:
        label_checks.append(
            pa.Check.isin(
                valid_labels,
                error=f"Label must be one of {valid_labels}",
                name="valid_label_domain",
            )
        )

    return pa.DataFrameSchema(
        columns={
            label_col: pa.Column(
                str,
                nullable=allow_nulls,
                checks=label_checks,
                coerce=False,
            ),
            text_col: pa.Column(
                str,
                nullable=allow_nulls,
                checks=text_checks,
                coerce=False,
            ),
        },
        checks=[
            pa.Check(
                lambda df: len(df) >= min_rows,
                error=f"Dataset must contain at least {min_rows} rows",
                name="min_row_count",
            )
        ],
        strict=False,
    )


def validate_dataframe(df: pd.DataFrame, cfg: DictConfig) -> dict[str, Any]:
    """Validate a DataFrame against the Pandera schema and return a structured report."""
    text_col = str(cfg.data.text_col)
    label_col = str(cfg.data.label_col)
    schema = build_raw_schema(cfg)

    report: dict[str, Any] = {
        "status": "passed",
        "raw_path": str(cfg.data.raw_path),
        "data_hash": data_hash(cfg.data.raw_path),
        "n_rows": int(len(df)),
        "columns": list(df.columns),
        "n_nulls": {col: int(df[col].isna().sum()) for col in df.columns},
        "n_unique_texts": int(df[text_col].nunique(dropna=True)) if text_col in df.columns else 0,
        "n_duplicate_texts": int(df[text_col].duplicated().sum()) if text_col in df.columns else 0,
        "class_distribution": (
            {str(k): int(v) for k, v in df[label_col].value_counts(dropna=False).items()}
            if label_col in df.columns
            else {}
        ),
        "failure_count": 0,
        "failures": [],
    }

    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        failure_cases = exc.failure_cases.copy()
        records = []
        for _, row in failure_cases.head(50).iterrows():
            records.append(
                {
                    "schema_context": str(row.get("schema_context", "")),
                    "column": str(row.get("column", "")),
                    "check": str(row.get("check", "")),
                    "failure_case": str(row.get("failure_case", ""))[:120],
                    "index": None if pd.isna(row.get("index")) else str(row.get("index")),
                }
            )
        report["status"] = "failed"
        report["failure_count"] = int(len(failure_cases))
        report["failures"] = records

    return report


def run_validation(cfg: DictConfig) -> dict[str, Any]:
    """Load raw CSV, run Pandera validation, persist report, and return status dict."""
    raw_path = Path(cfg.data.raw_path)
    report_path = Path(cfg.paths.validation_report)

    if not raw_path.exists():
        report = {
            "status": "failed",
            "raw_path": str(raw_path),
            "failure_count": 1,
            "failures": [{"check": "file_exists", "failure_case": f"Missing file: {raw_path}"}],
        }
        save_json(report, report_path)
        return report

    df = pd.read_csv(raw_path, encoding="utf-8", keep_default_na=True)
    report = validate_dataframe(df, cfg)
    save_json(report, report_path)
    return report


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint for the DVC `validate` stage."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    report = run_validation(cfg)
    if report["status"] != "passed":
        logger.error(
            "Data validation FAILED with %d schema violation(s). Failure report saved to %s",
            report["failure_count"],
            cfg.paths.validation_report,
        )
        for failure in report["failures"][:10]:
            logger.error("  - %s", failure)
        sys.exit(1)

    logger.info(
        "Data validation PASSED (%d rows, %d unique texts, %d duplicates). Report saved to %s",
        report["n_rows"],
        report["n_unique_texts"],
        report["n_duplicate_texts"],
        cfg.paths.validation_report,
    )


if __name__ == "__main__":
    main()
