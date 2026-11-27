"""Fit balanced one-vs-rest logistic regression and save fixed-split validation scores."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from competition_baseline import main as organizer
from experiments.make_split import ID_COLUMNS
from experiments.prepare_baseline import load_partition_issues
from experiments.validate_baseline import score_predictions


def prepare_partition(database, splits, partition):
    issues = load_partition_issues(database, splits, partition)
    prepared, skills = organizer.prepare_dataset(issues, label_start_column=None)
    if not prepared.index.equals(issues.index):
        raise ValueError(f"Text cleaning dropped issues from {partition}.")
    return issues[ID_COLUMNS], prepared, skills


def fit_and_score_text(training, held_out, skills, *, class_weight="balanced"):
    features, vectorizer = organizer.extract_text_features(training[organizer.TEXT_COLUMNS])
    targets = training[skills]
    targets = targets.loc[:, targets.any()]
    classifier = OneVsRestClassifier(LogisticRegression(class_weight=class_weight, max_iter=1000))
    classifier.fit(csr_matrix(features), targets)

    text = held_out["issue text"] + " " + held_out["issue description"]
    probabilities = classifier.predict_proba(vectorizer.transform(text))
    scores = pd.DataFrame(probabilities, index=held_out.index, columns=targets.columns)
    return scores.reindex(columns=skills, fill_value=0.0), targets.shape[1]


def fit_and_validate(database, split_csv):
    split_bytes = split_csv.read_bytes()
    splits = pd.read_csv(BytesIO(split_bytes))
    _, training, skills = prepare_partition(database, splits, "train")
    issue_ids, validation, validation_skills = prepare_partition(database, splits, "validation")
    if validation_skills != skills:
        raise ValueError("Training and validation skill columns differ.")
    scores, n_trained_skills = fit_and_score_text(training, validation, skills)
    cutoff = 0.50
    metrics = {
        "partition": "validation",
        "split_sha256": sha256(split_bytes).hexdigest(),
        "real_training_issues": len(training),
        "validation_issues": len(validation),
        "represented_training_skills": n_trained_skills,
        "scored_skills": len(skills),
        "threshold": cutoff,
        **score_predictions(validation[skills], scores.ge(cutoff), skills),
    }
    return issue_ids.join(scores), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("split_csv", type=Path)
    parser.add_argument("output_dir", type=Path, help="Directory for the scores CSV and metrics JSON")
    args = parser.parse_args()

    scores, metrics = fit_and_validate(args.database, args.split_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(metrics, indent=2)
    with TemporaryDirectory(dir=args.output_dir) as temp:
        scores_path = Path(temp) / "text_validation_scores.csv"
        metrics_path = Path(temp) / "text_validation.json"
        scores.to_csv(scores_path, index=False)
        metrics_path.write_text(summary + "\n", encoding="utf-8")
        scores_path.replace(args.output_dir / scores_path.name)
        metrics_path.replace(args.output_dir / metrics_path.name)
    print(summary)


if __name__ == "__main__":
    main()
