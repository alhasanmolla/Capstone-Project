# Capstone Project

An end-to-end MLOps project that trains a binary movie-review sentiment classifier and manages the data, model, experiment, and registration workflow. The project uses DVC for pipeline and data versioning, MLflow and DagHub for experiment tracking, and Scikit-learn for Bag-of-Words modeling.

**Repository:** [alhasanmolla/Capstone-Project](https://github.com/alhasanmolla/Capstone-Project)
**License:** [MIT](LICENSE)

---

## Table of Contents

- [Overview](#overview)
- [What This Project Demonstrates](#what-this-project-demonstrates)
- [Pipeline](#pipeline)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Dataset](#dataset)
- [Configuration](#configuration)
- [Installation](#installation)
- [Running the Pipeline](#running-the-pipeline)
- [Model Evaluation](#model-evaluation)
- [Prediction](#prediction)
- [Experiment Tracking and Registration](#experiment-tracking-and-registration)
- [Notebooks and Experiments](#notebooks-and-experiments)
- [Optional Integrations](#optional-integrations)
- [Current Status and Known Limitations](#current-status-and-known-limitations)
- [Contributing](#contributing)
- [Author](#author)
- [License](#license)

---

## Overview

This project converts IMDB-style text reviews into binary sentiment predictions:

- `1` / `positive` — positive review
- `0` / `negative` — negative review

The implementation covers data ingestion, text cleaning, train/test splitting, Bag-of-Words feature generation, Multinomial Naive Bayes training, model evaluation, experiment logging, and MLflow model registration.

The repository includes a reproducible DVC pipeline, reusable Python modules, experiment notebooks, generated evaluation reports, and an initial web application directory.

## What This Project Demonstrates

- Reproducible machine-learning stages with DVC
- Text preprocessing with NLTK
- Bag-of-Words feature engineering with Scikit-learn
- Multinomial Naive Bayes classification
- Train/test model evaluation
- Metric tracking with MLflow
- Remote experiment tracking with DagHub
- MLflow model registration and staging
- Environment and package management
- Modular source code organized by pipeline responsibility

## Pipeline

The complete pipeline is defined in [`dvc.yaml`](dvc.yaml). It consists of six stages:

```text
CSV data
   |
   v
Data ingestion
   |-- Filter positive and negative sentiments
   |-- Encode sentiment labels
   |-- Split into train and test sets
   v
Text preprocessing
   |-- Remove URLs and digits
   |-- Lowercase text
   |-- Remove punctuation and English stop words
   |-- Apply lemmatization
   v
Feature engineering
   |-- Fit CountVectorizer on training text
   |-- Save the fitted vectorizer
   |-- Generate train and test feature matrices
   v
Model building
   |-- Train Multinomial Naive Bayes
   |-- Save the trained model
   v
Model evaluation
   |-- Calculate accuracy, precision, recall, and AUC
   |-- Save metrics and run information
   |-- Log parameters, metrics, model, and artifacts to MLflow
   v
Model registration
   |-- Read the evaluation run ID
   |-- Register the model in MLflow
   |-- Move the new version to Staging
```

Pipeline parameters are stored in [`params.yaml`](params.yaml):

| Parameter | Default | Purpose |
|---|---:|---|
| `data_ingestion.test_size` | `0.25` | Percentage of data reserved for testing |
| `feature_engineering.max_features` | `50` | Maximum number of Bag-of-Words features |

The DVC lock file records dependencies, parameters, outputs, and hashes for the pipeline.

## Project Structure

```text
Capstone-Project/
├── data/
│   ├── raw/                         # DVC-managed train/test Parquet data
│   ├── interim/                     # Cleaned text data
│   ├── processed/                   # Bag-of-Words feature data
│   └── external/                    # Optional external data
├── docs/                            # Sphinx documentation sources
├── models/
│   ├── model.pkl                    # Trained classifier
│   └── vectorizer.pkl               # Fitted CountVectorizer
├── notebooks/
│   ├── DataIngestion.ipynb
│   ├── exp1.ipynb
│   ├── exp2_bow_vs_tfidf.py
│   └── exp3_lor_bow_hp.py
├── reports/
│   ├── metrics.json                 # Latest evaluation metrics
│   └── model_info.json              # MLflow run and model information
├── src/
│   ├── data/
│   │   ├── data_ingestion.py        # Load, split, and encode data
│   │   └── data_preprocessing.py   # Clean review text
│   ├── features/
│   │   └── feature_engineering.py   # Generate Bag-of-Words features
│   ├── model/
│   │   ├── model_building.py        # Train the classifier
│   │   ├── model_evaluation.py      # Evaluate and log the model
│   │   ├── predict_model.py         # Run a prediction pipeline
│   │   └── register_model.py        # Register the model with MLflow
│   ├── connections/
│   │   ├── s3_connection.py         # Optional AWS S3 integration
│   │   └── ssms_connection.py       # Optional SQL Server integration
│   └── logger/
│       └── __init__.py              # Project logger setup
├── web_app/
│   ├── app.py                       # Flask entry point
│   └── templates/index.html         # Placeholder web template
├── dvc.yaml                         # DVC pipeline definition
├── dvc.lock                         # Reproducibility lock file
├── params.yaml                      # Configurable pipeline parameters
├── requirements.txt                 # Python dependencies
└── setup.py                         # Package metadata
```

## Technology Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy, PyArrow |
| Text processing | NLTK |
| Machine learning | Scikit-learn |
| Pipeline/versioning | DVC |
| Experiment tracking | MLflow |
| Remote tracking | DagHub |
| Web framework | Flask |
| Visualization | Matplotlib |
| Data storage options | CSV, Parquet, AWS S3 |
| Database option | SQL Server through `pyodbc` |
| Package metadata | Setuptools |

## Dataset

The ingestion module loads the source CSV from:

`https://raw.githubusercontent.com/vikashishere/Datasets/refs/heads/main/data.csv`

The source is expected to contain at least:

- `review` — text used as model input
- `sentiment` — either `positive` or `negative`

The ingestion stage filters non-binary sentiment values, maps `positive` to `1` and `negative` to `0`, and performs a deterministic 75/25 train/test split with `random_state=42`.

## Configuration

The main pipeline settings are in `params.yaml`.

```yaml
data_ingestion:
  test_size: 0.25

feature_engineering:
  max_features: 50
```

For a new test run, change these values and execute `dvc repro`.

## Installation

Python 3.10 or a compatible Python 3 environment is recommended.

```bash
git clone https://github.com/alhasanmolla/Capstone-Project.git
cd Capstone-Project

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the virtual environment with:

```powershell
.venv\Scripts\Activate.ps1
```

The repository is also configured as an editable package through `setup.py`, and `requirements.txt` includes `-e .`.

## Running the Pipeline

Reproduce every pipeline stage:

```bash
dvc repro
```

Run only the pipeline stage currently changed:

```bash
dvc repro -s data_ingestion
dvc repro -s model_evaluation
```

Display pipeline DAG:

```bash
dvc dag
```

Pull DVC-managed data from a configured remote:

```bash
dvc pull
```

Push generated DVC outputs:

```bash
dvc push
```

The repository's current DVC configuration uses a local remote named `mylocal` that points to `../local_s3`. Update or replace this remote before using DVC storage outside the current environment.

Individual stages can be run directly from the repository root:

```bash
python src/data/data_ingestion.py
python src/data/data_preprocessing.py
python src/features/feature_engineering.py
python src/model/model_building.py
python src/model/model_evaluation.py
python src/model/register_model.py
```

## Model Evaluation

The latest committed metrics are available in [`reports/metrics.json`](reports/metrics.json):

| Metric | Value |
|---|---:|
| Accuracy | 0.632 |
| Precision | 0.6522 |
| Recall | 0.5000 |
| AUC | 0.7382 |

These are the recorded report values and may change when the source data or pipeline parameters are updated.

Metrics are written to `reports/metrics.json` and experiment details are intended to be logged to the `my-dvc-pipeline` MLflow experiment.

## Prediction

Use the prediction pipeline directly from Python:

```python
from src.model.predict_model import PredictionPipeline

pipeline = PredictionPipeline()
print(pipeline.predict("This movie is wonderful and deeply moving."))
print(pipeline.predict("The plot was boring and the acting was terrible."))
```

The prediction pipeline:

1. Loads `models/vectorizer.pkl`
2. Cleans the supplied review
3. Applies the fitted Bag-of-Words vectorizer
4. Loads `models/model.pkl`
5. Returns `Positive` or `Negative`

The required model and vectorizer artifacts must exist before calling prediction. Generate them with `dvc repro`.

## Experiment Tracking and Registration

The evaluation and registration modules are configured for DagHub-hosted MLflow:

- Tracking URI: `https://dagshub.com/alhasannur99/Capstone-Project.mlflow`
- Experiment: `my-dvc-pipeline`
- Registered model name: `my_model`
- Initial model stage: `Staging`

Credentials may be required for private or write-enabled tracking. The modules contain an environment-variable-based production pattern for `CAPSTONE_TEST`, but it is currently commented out.

Do not place real service credentials directly in source files. Export them through environment variables or your secret-management provider.

## Notebooks and Experiments

The `notebooks/` directory contains exploratory work for:

- Data ingestion
- Bag-of-Words features
- TF-IDF experimentation
- Logistic Regression comparison

Open notebooks with Jupyter:

```bash
python -m pip install jupyter
jupyter notebook notebooks/
```

Notebook filenames are retained for experimentation and may not reflect every module in the reproducible DVC pipeline.

## Optional Integrations

### AWS S3

`src/connections/s3_connection.py` provides a reusable helper for reading CSV data from S3. Install AWS credentials through environment variables or an authenticated AWS profile rather than editing the source.

### SQL Server

`src/connections/ssms_connection.py` contains an example SQL Server reader using Windows authentication and `pyodbc`. Update `src/connections/config.json` for the target server, database, and table, and keep credentials out of version control.

### Flask Web Application

A Flask application directory exists under `web_app/`. The current `app.py` and `index.html` are placeholders and do not yet expose a working prediction endpoint or form.

## Current Status and Known Limitations

- The DVC pipeline is reproducible when required data and remotes are available.
- The committed repository does not include every generated data/model artifact.
- The Flask web application is not yet implemented.
- Model evaluation and registration depend on external DagHub credentials and connectivity.
- The S3 remote configured in `.dvc/config` is environment-specific.
- SQL Server connectivity requires a compatible `pyodbc` driver and Windows-authenticated environment.
- The source includes two hard-coded MLflow/DagHub account names that may need updating for another maintainer.
- The recorded metrics do not establish production readiness.

## Contributing

1. Fork or clone the repository.
2. Create a focused feature branch.
3. Make and test source or documentation changes.
4. Run `dvc repro` when pipeline behavior changes.
5. Commit and open a pull request.

Before submitting changes that affect data or model outputs, include the relevant DVC lock-file updates and explain how metrics changed.

## Author

**Al Hasan Mollah**

GitHub: [@alhasanmolla](https://github.com/alhasanmolla)

## License

This project is licensed under the [MIT License](LICENSE).
