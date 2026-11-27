"""Score a fitted baseline on real validation issues across all source skills."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from competition_baseline import main as organizer
from experiments.make_split import ID_COLUMNS
from experiments.prepare_baseline import load_partition_issues


def score_predictions(truth, predictions, trained_skills):
    # The forest predicts only represented training skills. Unseen skills get a negative prediction.
    flags = pd.DataFrame(predictions, columns=trained_skills)
    flags = flags.reindex(columns=truth.columns, fill_value=0).to_numpy(dtype=bool)
    actual = truth.to_numpy(dtype=bool)
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, flags, average="micro", zero_division=0
    )
    correct = int(np.count_nonzero(actual & flags))
    return {
        "true_positives": correct,
        "false_positives": int(flags.sum()) - correct,
        "false_negatives": int(actual.sum()) - correct,
        "micro_precision": float(precision),
        "micro_recall": float(recall),
        "micro_f1": float(f1),
    }


def load_forest_split(model, split_csv):
    split_bytes = split_csv.read_bytes()
    if sha256(split_bytes).hexdigest() != model["split_sha256"]:
        raise ValueError("The split CSV differs from the one used for training.")
    splits = pd.read_csv(BytesIO(split_bytes))
    train_ids = splits.loc[splits["split"].eq("train"), ID_COLUMNS].reset_index(drop=True)
    if not train_ids.equals(model["real_issue_ids"].reset_index(drop=True)):
        raise ValueError("The fitted model's training IDs differ from the saved split.")
    return splits


def score_forest(model, prepared, skills):
    if skills != model["all_label_names"]:
        raise ValueError("Skill columns differ from those used by the fitted forest.")
    text = prepared["issue text"] + " " + prepared["issue description"]
    features = model["vectorizer"].transform(text)
    predictions = model["forest"].predict(features)
    return score_predictions(prepared[skills], predictions, model["label_names"])


def validate(model, database, split_csv):
    splits = load_forest_split(model, split_csv)
    validation = load_partition_issues(database, splits, "validation")
    prepared, skills = organizer.prepare_dataset(validation, label_start_column=None)
    if len(prepared) != len(validation):
        raise ValueError("Validation rows differ from the expected dataset.")
    forest = model["forest"]
    return {
        "partition": "validation",
        "split_sha256": model["split_sha256"],
        "training_rows": model["training_rows"],
        "real_training_issues": len(model["real_issue_ids"]),
        "validation_issues": len(prepared),
        "scored_skills": len(skills),
        "represented_training_skills": len(model["label_names"]),
        "trees": len(forest.estimators_),
        "random_state": forest.random_state,
        **score_forest(model, prepared, skills),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("split_csv", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    result = validate(joblib.load(args.model), args.database, args.split_csv)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
