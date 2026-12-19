"""Unit tests for the BBC News MLOps pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

from bbc_mlops.features import build_tfidf_pipeline
from bbc_mlops.models import WordVocab
from bbc_mlops.prepare import TextPreprocessor
from bbc_mlops.quality_gate import check_quality_gate
from bbc_mlops.tracking import data_hash, flatten, git_sha, resolve_mlflow_uri
from bbc_mlops.utils import CONF_DIR
from bbc_mlops.validate import validate_dataframe


@pytest.fixture()
def base_cfg():
    """Load default Hydra configuration directly from conf/."""
    with initialize_config_dir(version_base=None, config_dir=CONF_DIR):
        return compose(config_name="config")


def test_hydra_model_overrides():
    """Verify Hydra config groups and CLI-style parameter overrides resolve cleanly."""
    with initialize_config_dir(version_base=None, config_dir=CONF_DIR):
        cfg_lr = compose(config_name="config", overrides=["model=logreg", "model.C=5.0"])
        assert cfg_lr.model.name == "logreg"
        assert cfg_lr.model.C == 5.0

        cfg_nb = compose(config_name="config", overrides=["model=naive_bayes", "model.alpha=0.25"])
        assert cfg_nb.model.name == "naive_bayes"
        assert cfg_nb.model.alpha == 0.25

        cfg_lstm = compose(
            config_name="config",
            overrides=["model=lstm", "model.hidden_dim=64", "preprocessing=stem"],
        )
        assert cfg_lstm.model.name == "lstm"
        assert cfg_lstm.model.hidden_dim == 64
        assert cfg_lstm.preprocessing.normalization == "stem"


def test_flatten_nested_dict():
    """Verify nested Hydra dicts flatten cleanly for MLflow param logging."""
    nested = {
        "seed": 42,
        "model": {"name": "logreg", "C": 2.0, "class_weight": None},
        "data": {"valid_labels": ["business", "sport"]},
    }
    flat = flatten(nested)
    assert flat == {
        "seed": 42,
        "model.name": "logreg",
        "model.C": 2.0,
        "model.class_weight": "null",
        "data.valid_labels": "business,sport",
    }


def test_git_sha_and_data_hash(tmp_path: Path):
    """Verify git SHA returns a hex string and data_hash reads `.dvc` MD5 pointers."""
    sha = git_sha()
    assert isinstance(sha, str) and len(sha) >= 6

    fake_csv = tmp_path / "sample.csv"
    fake_csv.write_text("category,text\nsport,football match results today\n", encoding="utf-8")
    fake_dvc = tmp_path / "sample.csv.dvc"
    fake_dvc.write_text(
        "outs:\n- md5: 0123456789abcdef0123456789abcdef\n  path: sample.csv\n",
        encoding="utf-8",
    )
    assert data_hash(fake_csv) == "0123456789abcdef0123456789abcdef"


def test_mlflow_fallback_when_server_unreachable():
    """Verify resolve_mlflow_uri falls back gracefully when no server listens on a port."""
    # Port 59999 is closed in test environments
    uri, used_fallback = resolve_mlflow_uri(
        tracking_uri="http://127.0.0.1:59999",
        fallback_uri="sqlite:///mlflow_fallback.db",
        timeout=0.2,
    )
    assert used_fallback is True
    assert uri == "sqlite:///mlflow_fallback.db"


def test_pandera_validation_passes_valid_data(base_cfg):
    """Valid rows matching schema constraints must pass Pandera validation."""
    base_cfg.validation.min_rows = 2
    df = pd.DataFrame(
        {
            "category": ["sport", "tech", "business"],
            "text": [
                "football team wins championship final match in london",
                "new semiconductor chip boosts laptop battery efficiency",
                "central bank reports quarterly inflation figures",
            ],
        }
    )
    report = validate_dataframe(df, base_cfg)
    assert report["status"] == "passed"
    assert report["failure_count"] == 0


def test_pandera_validation_catches_unknown_label_and_empty_text(base_cfg):
    """Corrupted data with an unknown label, null, or empty text must fail validation."""
    base_cfg.validation.min_rows = 2
    df = pd.DataFrame(
        {
            "category": ["sport", "unknown_topic", "tech"],
            "text": [
                "valid football article with sufficient length",
                "some text with an invalid category label",
                "   ",
            ],
        }
    )
    report = validate_dataframe(df, base_cfg)
    assert report["status"] == "failed"
    assert report["failure_count"] >= 2
    checks = " | ".join(f["check"] for f in report["failures"])
    assert "Label must be one of" in checks
    assert "non-whitespace characters" in checks


def test_preprocessing_lemmatize_vs_stem():
    """Lemmatization and stemming must produce distinct normalized outputs without URLs."""
    with initialize_config_dir(version_base=None, config_dir=CONF_DIR):
        cfg_lem = compose(config_name="config", overrides=["preprocessing=lemmatize"])
        cfg_stem = compose(config_name="config", overrides=["preprocessing=stem"])

    sample = "Running corporations announced http://example.com/news studies and connections!"
    out_lem = TextPreprocessor(cfg_lem.preprocessing).clean_one(sample)
    out_stem = TextPreprocessor(cfg_stem.preprocessing).clean_one(sample)

    assert "http" not in out_lem
    assert "http" not in out_stem
    assert out_lem != out_stem


def test_tfidf_and_vocab_shapes(base_cfg):
    """Verify TF-IDF feature matrix and LSTM vocabulary encoding dimensions."""
    texts = [
        "football match stadium player goal",
        "stock market revenue profit company",
        "software computer chip network internet",
    ]
    pipe = build_tfidf_pipeline(base_cfg.features)
    mat = pipe.fit_transform(texts)
    assert mat.shape[0] == 3
    assert mat.shape[1] > 5

    vocab = WordVocab(max_size=20).fit(texts)
    encoded = vocab.encode_batch(texts, max_len=8)
    assert encoded.shape == (3, 8)
    assert encoded[0, -1] == 0  # padded tail


def test_quality_gate_pass_and_fail(base_cfg):
    """Verify quality gate enforces minimum accuracy and macro F1 thresholds."""
    good = {"best_model": "logreg", "best_accuracy": 0.975, "best_macro_f1": 0.974}
    bad = {"best_model": "naive_bayes", "best_accuracy": 0.85, "best_macro_f1": 0.84}

    res_pass = check_quality_gate(good, base_cfg)
    res_fail = check_quality_gate(bad, base_cfg)

    assert res_pass["status"] == "passed"
    assert res_fail["status"] == "failed"
