# Project: Build an MLOps chain for document classification

## Context and mission

We give you working code and a dataset. You deliver a **complete MLOps chain** around them: anyone must be able to clone your repository, run one command, and rebuild the same models, with every run recorded.

The machine learning task is simple on purpose: classify news articles into five topics. The grade does not depend on the accuracy you reach, but on how reliable, traceable and reproducible your chain is.

Picture the situation: a colleague has left the team, and you inherit scripts that work on their laptop. Your job is to make this work **repeatable, traceable and safe to change**, with these tools:

- **Git** for the code and the history of the project
- **Hydra** for the configuration of every run
- **DVC** for the data, and **DVC pipelines** for the sequence of steps
- **MLflow** for the experiments and the models
- **Pandera** for data validation (optional)

## What we provide

- **The data**: the bbc-text dataset, about 2,225 articles, each with one label among business, entertainment, politics, sport, tech.
- **`Main_ML.py`**: TF-IDF features, then a Logistic Regression and a Multinomial Naive Bayes classifier.
- **`Main_DL.py`**: an LSTM classifier.
- **Reference accuracies**, to check that your results are plausible:

| Model                         | Accuracy |
| ----------------------------- | -------- |
| Logistic Regression           | 96.58%   |
| Multinomial Naive Bayes       | 94.97%   |
| LSTM, 1 layer                 | 99.22%   |
| BERT (fine-tuned with ktrain) | 99.60%   |

The provided scripts are a starting point and have no structure: parameters are written in the code, outputs are not recorded, and nothing explains how to rerun them. You are free to rewrite them, as long as the models stay comparable to the references.

## The target chain

```text
+--------------------------------------------------------------------+
| Hydra: conf/ holds every parameter (seed, preprocessing, TF-IDF,   |
|        one file per model)                                         |
+--------------------------------------------------------------------+
                                |  feeds every stage
                                v
 DVC pipeline (dvc.yaml)
 [validate] -> [prepare] -> [features] -> [train] -> [evaluate]
  optional      clean,       TF-IDF      one per     metrics,
  gate          split                    model       plots
                   |                        |           |
              push, pull                runs logged     |
                   v                        v           v
 +---------------------------+   +-------------------------------+
 | DVC remote                |   | MLflow                        |
 | raw and processed data,   |   | parameters, metrics, plots,   |
 | models                    |   | models, tags                  |
 +---------------------------+   +-------------------------------+

+--------------------------------------------------------------------+
| Git: code, conf/, dvc.yaml, dvc.lock and the .dvc files            |
| The history that ties code, configuration and data versions        |
| together                                                           |
+--------------------------------------------------------------------+
```

The tools do different jobs. Hydra provides the parameters, DVC decides which stages must run and stores the data, MLflow records what happened in each run, and Git keeps the history of the code, the configuration and the pointers to the data.

## Work packages

### 1. Repository and Git workflow

- Organise the project (`src/`, `conf/`, `tests/`, `data/`, `README`), with a `.gitignore` that excludes data, models and MLflow files.
- Work with small, meaningful commits and at least one feature branch merged by a pull request. Tag the important states (for example `data-v1`, `baseline`, `final`).
- Describe the environment (a `pyproject.toml` or `requirements` file with pinned versions) and how to install it.

### 2. Configuration with Hydra

- Remove every value written in the code: paths, seed, test size, preprocessing choices, TF-IDF settings, model hyperparameters. Put them in `conf/` as YAML files, with one file per model (for example `model/logreg.yaml`, `model/naive_bayes.yaml`, `model/lstm.yaml`).
- Choose a model or change a value from the command line (`python src/train.py model=logreg model.C=2`), and run a sweep with `--multirun`.
- Hydra writes each run's resolved configuration in its output folder: keep it with the results of the run.

### 3. Data versioning with DVC

- Track the raw dataset with `dvc add`. Commit the small `.dvc` file, not the data.
- Configure a **local DVC remote** (a folder outside the repository), run `dvc push`, and keep its path out of Git (`.dvc/config.local`).
- Create **a second version of the data** (for example remove duplicated texts, or apply another cleaning rule), track it, and tag both Git commits.
- Prove that you can go back to the first version with `git checkout` and `dvc checkout`, and restore data from the remote with `dvc pull` after deleting the local copy.

### 4. Pipeline with DVC

- Turn the scripts into stages of a `dvc.yaml`: `prepare` (cleaning, tokenization, optional lemmatization, train/test split), `features` (TF-IDF), `train` (one stage per model, written with `foreach`), `evaluate` (metrics, confusion matrices, word clouds).
- Each stage declares its `deps`, its `outs`, and the **configuration it depends on**: the Hydra files it reads must be listed, so that a change in a parameter reruns only the stages concerned. Explain in the report how you connected Hydra and DVC.
- Declare metrics (`cache: false`) and plots. Commit `dvc.yaml` and `dvc.lock`.
- Show the graph with `dvc dag`. Show that `dvc repro` skips the stages whose inputs did not change.
- BERT fine-tuning is expensive. You may run it as a separate stage executed once, or outside the pipeline and record its result in MLflow. Justify your choice.

### 5. Tracking with MLflow

- Set up an MLflow Tracking Server (local, Docker Compose allowed). Every training run logs its parameters, its metrics (at least accuracy and macro F1) and its artifacts (confusion matrix, word clouds, the model).
- **Link the tools**: log as MLflow tags the Git commit and the hash of the input data (read from the `.dvc` file or from `dvc.lock`), so that any run can be traced back to the exact code and data. Show the way back for one run.
- If the MLflow server is not reachable, the pipeline must still run: use a local tracking URI as a fallback.

### 6. Experiments and results

- Run at least **three experiments** per classical model and two hyperparameters for the LSTM, with Hydra multirun or with `dvc exp run -S`. Compare the runs with `dvc exp show` or `dvc metrics diff` and in the MLflow UI.
- Compare at least two choices of preprocessing and the two data versions.
- Keep the best configuration, commit it, and analyse the results (see the report).

## Optional: data validation with Pandera

Add a validation step to the pipeline, before any training.

- Write a schema for the raw data: a text column that is not empty, a label column limited to the five classes, no missing values.
- Run it as a `validate` stage of `dvc.yaml`. If a rule fails, the stage fails and the pipeline stops. The failure report is saved as a file.
- Show it working: break the data on purpose (an unknown label, an empty text) and show that the pipeline refuses to train.
- Bonus idea: add a quality gate stage that fails when the best test accuracy is under a threshold you justify.

## Deliverables and the reproducibility check

The work is **individual**. You submit on Moodle:

- **The repository** (or an archive of it) with the commented code, `conf/`, `dvc.yaml`, `dvc.lock`, the `.dvc` files, the environment file, the tests if any, and a `README`. The data is not in Git.
- **The DVC remote folder**, zipped, so that `dvc pull` works on another machine. Leave BERT models out of it if they are too large, and say so in the `README`.
- **A report in PDF** (next section).

The `README` must give the commands to rebuild everything, in this form:

1. clone the repository and install the environment
2. start MLflow (or use the local fallback)
3. restore the data (`dvc pull`)
4. rebuild the models (`dvc repro`)

We will run these commands on a clean copy. A chain that cannot be rebuilt this way loses most of the points of the pipeline and the reproducibility criteria.

## Report chapters

The report is in PDF and is organised in these chapters. A high quality of analysis is expected, not a list of commands.

1. **Description of the project**: the task, the data, the architecture of your chain (a diagram of your own).
2. **The tools and why they are needed**: what Git, Hydra, DVC, MLflow (and Pandera if used) each do, and what problem each one removes. How do they divide the work, and where do they overlap?
3. **Data and preprocessing**: the preprocessing choices, the two data versions, and how you can go from one to the other.
4. **The pipeline**: the stages, `dvc dag`, how Hydra and DVC are connected, and the proof that `dvc repro` reruns only what changed.
5. **Experiment tracking and hyperparameter optimisation**: screenshots of the MLflow UI and of `dvc exp show`, and how you trace a run back to its code and data.
6. **Exploitation of the results**: comparison of the models, confusion matrices, error analysis, and the limits of your chain.
7. **Critical review**: what would break in production, and what you would add next (for example CI, a model registry, monitoring).

## Submission

Deadline : December 30th, 2026 

Send your work by email to **[nicolas.sidere@univ-lr.fr]** before the , with the subject line **[USTH-MLOPS-M2-2026] Project - LASTNAME Firstname**. The tag in square brackets must be written exactly as shown: submissions are sorted automatically by this tag, and an email with a different subject may not be taken into account. Attach the report (PDF) and the repository as an archive (`.zip`). If the DVC remote folder is too large for an email, add a download link (a shared folder with access for the teacher), and check that the link works without a login. You will receive an acknowledgement of receipt;
