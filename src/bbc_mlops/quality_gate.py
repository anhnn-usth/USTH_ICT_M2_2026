"""Bonus quality gate stage that blocks promotion if test metrics fall below configured thresholds."""

from __future__ import annotations

import logging
import sys
from typing import Any

import hydra
from omegaconf import DictConfig

from bbc_mlops.utils import CONF_DIR, load_json, save_json

logger = logging.getLogger(__name__)


def check_quality_gate(summary: dict[str, Any], cfg: DictConfig) -> dict[str, Any]:
    """Compare best pipeline accuracy & macro F1 against Hydra-configured thresholds."""
    min_acc = float(cfg.quality_gate.min_accuracy)
    min_f1 = float(cfg.quality_gate.min_macro_f1)
    best_acc = float(summary["best_accuracy"])
    best_f1 = float(summary["best_macro_f1"])

    passed = (best_acc >= min_acc) and (best_f1 >= min_f1)
    return {
        "status": "passed" if passed else "failed",
        "best_model": str(summary["best_model"]),
        "best_accuracy": round(best_acc, 5),
        "min_accuracy_threshold": min_acc,
        "accuracy_margin": round(best_acc - min_acc, 5),
        "best_macro_f1": round(best_f1, 5),
        "min_macro_f1_threshold": min_f1,
        "macro_f1_margin": round(best_f1 - min_f1, 5),
    }


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint for the DVC `quality_gate` stage."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    summary = load_json(cfg.paths.summary_metrics)
    report = check_quality_gate(summary, cfg)
    save_json(report, cfg.paths.quality_gate_report)

    if report["status"] != "passed":
        logger.error(
            "QUALITY GATE FAILED: best model '%s' achieved acc=%.4f (min %.4f), macro_f1=%.4f (min %.4f)",
            report["best_model"],
            report["best_accuracy"],
            report["min_accuracy_threshold"],
            report["best_macro_f1"],
            report["min_macro_f1_threshold"],
        )
        sys.exit(1)

    logger.info(
        "QUALITY GATE PASSED: best model '%s' achieved acc=%.4f (>= %.4f) and macro_f1=%.4f (>= %.4f)",
        report["best_model"],
        report["best_accuracy"],
        report["min_accuracy_threshold"],
        report["best_macro_f1"],
        report["min_macro_f1_threshold"],
    )


if __name__ == "__main__":
    main()
