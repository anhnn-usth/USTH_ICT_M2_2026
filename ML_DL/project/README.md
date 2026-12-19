# BBC News Document Classification — Reproducible MLOps Chain

A complete, reproducible MLOps pipeline for multi-class news classification (5 BBC topics: `business`, `entertainment`, `politics`, `sport`, `tech`) built with **Git**, **Hydra**, **DVC**, **MLflow**, and **Pandera**.

## Architecture

```text
conf/ (Hydra YAML configs: data, validation, preprocessing, features, model/*, mlflow, quality_gate)
   |
   v
DVC Pipeline (dvc.yaml)
  [validate] -> [prepare] -> [features] ------> [train@logreg, train@naive_bayes] --+
   (Pandera)     (clean &       (TF-IDF)                                            |--> [evaluate] -> [quality_gate]
                  split)  +-------------------> [train@lstm (PyTorch BiLSTM)] ------+
                                                                                       (metrics, CMs, word clouds,
                                                                                        error analysis, MLflow logs)
Optional standalone stage (GPU recommended, weights excluded from DVC remote):
  python -m bbc_mlops.train_bert model=bert  ---> logged to MLflow with git_sha + data_hash
```

## Quick Rebuild on a Clean Machine (4 Steps)

### 1. Clone the repository and install the environment

```bash
# Extract or clone the repository, then enter the project root
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .
```

### 2. Start MLflow (or use the automatic local fallback)

Option A — local MLflow Tracking Server inside the virtual environment:

```bash
bash scripts/start_mlflow.sh
# UI available at http://127.0.0.1:5000
```

Option B — Docker Compose (optional):

```bash
docker compose up -d --build
```

Option C — **no server needed**: if `http://127.0.0.1:5000` is unreachable, the pipeline automatically falls back to `sqlite:///mlflow_fallback.db` so `dvc repro` always succeeds offline.

### 3. Restore the data from the DVC remote

Unzip the provided DVC remote archive (e.g. into `~/dvc-remote-bbc-mlops`), register it locally in `.dvc/config.local` (never committed to Git), and pull:

```bash
dvc remote add -d --local storage /path/to/dvc-remote-bbc-mlops
dvc pull
```

### 4. Rebuild the models

```bash
dvc repro
```

To force a full recomputation from scratch (ignoring cached stage outputs):

```bash
dvc repro --force
```

## Common Workflows

### Inspect the pipeline DAG, metrics, and experiments

```bash
dvc dag
dvc metrics show
dvc exp show
pytest
```

### Hydra CLI overrides & sweeps

```bash
# Override a single hyperparameter
python src/bbc_mlops/train.py model=logreg model.C=5.0

# Run a Hydra multirun hyperparameter sweep
python src/bbc_mlops/train.py --multirun model=logreg model.C=0.5,1.0,2.0,5.0

# Run a DVC experiment with parameter override
dvc exp run -S conf/model/naive_bayes.yaml:alpha=0.1

# Switch preprocessing strategy (lemmatization vs Snowball stemming)
dvc exp run -S conf/pipeline.yaml:preprocessing=stem
```

### Switch between Dataset v1 (raw, 2,225 rows) and v2 (deduplicated, 2,126 rows)

```bash
git checkout data-v1 && dvc checkout
git checkout data-v2 && dvc checkout
git checkout main    && dvc checkout
```

### Optional BERT fine-tuning

BERT fine-tuning (`bert-base-uncased`, ~440 MB weights) is intentionally executed outside `dvc repro` and its binary weights are omitted from the DVC remote archive to keep the submission lightweight and rebuildable on CPU-only machines. To reproduce the BERT run (GPU recommended):

```bash
python -m bbc_mlops.train_bert model=bert
```

Metrics, confusion matrix, learning curves, resolved Hydra config, and `git_sha`/`data_hash` tags are logged to the same MLflow experiment.

## Final Results (`data-v2`, 2,126 Unique Articles, 0% Train/Test Overlap)

| Model | Configuration | Test Accuracy | Macro F1 | Train Time |
|---|---|---:|---:|---:|
| **Multinomial Naive Bayes** | `alpha=0.05`, TF-IDF `(1,2)`, lemmatize | **97.93%** | **97.83%** | 1.6 s (CPU) |
| **Logistic Regression** | `C=5.0`, TF-IDF `(1,2)`, lemmatize | **97.93%** | **97.85%** | 15.6 s (CPU) |
| **BiLSTM (1-layer)** | `H=128, E=128, dropout=0.25, lr=1.5e-3` | **97.18%** | **97.04%** | 7.8 s (GPU) |
| **BERT (fine-tuned)** | `bert-base-uncased`, `ep=4, lr=3e-5` | **98.31%** | **98.27%** | 122.3 s (GPU) |

- **Pandera validation gate (`validate`)**: blocks training on schema violations (nulls, empty text, unknown categories) and writes `reports/validation_report.json`.
- **Quality gate (`quality_gate`)**: PASSED (best pipeline accuracy **97.93%** vs. 93.0% threshold).
- **Git milestones**: `data-v1` (raw 2,225 rows), `baseline` (PR #1 pipeline on v1), `data-v2` (deduplicated 2,126 rows), `final` (PR #2 tuned pipeline + BERT + PDF report).
- **PDF Report**: [reports/MLOps_Document_Classification_Report.pdf](reports/MLOps_Document_Classification_Report.pdf).

## Project Structure

```text
.
├── conf/                       # Hydra YAML configs (one file per model & component)
├── data/
│   └── raw/bbc-text.csv.dvc    # DVC pointer to raw dataset (CSV excluded from Git)
├── docker/ & docker-compose.yml# Optional containerized MLflow Tracking Server
├── legacy/                     # Original unrefactored Main_ML.py & Main_DL.py
├── reports/                    # Committed metrics JSON, plots CSV, figures, PDF report
├── scripts/                    # Helper scripts (MLflow launcher, data v2 builder)
├── src/bbc_mlops/              # Modular pipeline package
├── tests/                      # Pytest unit test suite
├── dvc.yaml & dvc.lock         # DVC pipeline definition & locked hashes
├── pyproject.toml              # Package metadata & pinned dependencies
└── requirements.txt            # Pinned portable dependency list
```
