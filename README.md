# CS440 · Predicting skills from GitHub issues

## Setup

From the repository root, use Python 3.11 to install the dependencies and download the dataset used in the report.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r competition_baseline/requirements.txt

mkdir -p run
curl -fL https://huggingface.co/datasets/NLBSE/SkillCompetition/resolve/0c520b8b6d5482f326e02982d66e986938e01a94/skillscope_data_v2.zip -o run/skillscope_data_v2.zip
unzip -o run/skillscope_data_v2.zip -d run
```

## Run the demo

```sh
python experiments/threshold_demo.py run/skillscope_data_v2.db
```

The demo trains a classifier for the Logging skill. Lowering the cutoff from 0.50 to 0.35 increases correct validation predictions from 58 to 94 and false alarms from 12 to 27.

## Reproduce the final ensemble

Run these commands in order. They reuse the saved split and model selection, train the forest, choose the ensemble cutoffs on validation, and score the 614 test issues.

```sh
cp data/v2/issue_splits.csv data/v2/nested_folds.csv data/v2/ensemble_cv.json \
   data/v2/baseline_validation.json data/v2/test_results.json run/
db=run/skillscope_data_v2.db
python -m experiments.prepare_baseline "$db" run/issue_splits.csv run/training.joblib
python -m experiments.fit_baseline run/training.joblib run/forest.joblib --jobs 4
python -m experiments.ensemble_evaluate validation "$db" run run/forest.joblib run/ensemble_validation.json
python -m experiments.ensemble_evaluate test "$db" run run/forest.joblib run/ensemble_test.json \
    --predictions run/ensemble_test_predictions.csv
```

In `run/ensemble_test.json`, the expected ensemble scores are **83.00% micro-precision**, **35.60% micro-recall**, and **49.83% micro-F1**. The CSV contains the 217 predicted skill labels for each test issue.
