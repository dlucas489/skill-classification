"""Evaluate the fitted forest and the frozen two-cutoff text classifier on the test split."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import joblib
import pandas as pd

from experiments.make_split import ID_COLUMNS
from experiments.text_classifier import fit_and_score_text, prepare_partition
from experiments.validate_baseline import load_forest_split, score_forest, score_predictions


COMMON_CUTOFF = 0.50
OTHER_CUTOFF = 0.85


def evaluate(database, data_dir, forest):
    splits = load_forest_split(forest, data_dir / "issue_splits.csv")
    selection_bytes = (data_dir / "two_cutoff_validation.json").read_bytes()
    selection = json.loads(selection_bytes)
    if selection["partition"] != "validation" or selection["split_sha256"] != forest["split_sha256"]:
        raise ValueError("The cutoff search and forest must use the same saved split.")
    best = selection["best"]
    if (best["common_cutoff"], best["other_cutoff"]) != (COMMON_CUTOFF, OTHER_CUTOFF):
        raise ValueError("The recorded validation cutoffs differ from the frozen pair.")

    _, training, skills = prepare_partition(database, splits, "train")
    prevalence = training[skills].mean()
    common_skills = prevalence.index[prevalence >= 0.50].tolist()
    if selection["common_min_training_frequency"] != 0.50 or common_skills != selection["common_skills"]:
        raise ValueError("The common skills differ from the training-frequency group used on validation.")
    cutoffs = pd.Series(OTHER_CUTOFF, index=skills)
    cutoffs.loc[common_skills] = COMMON_CUTOFF

    test_ids, test, test_skills = prepare_partition(database, splits, "test")
    expected_ids = splits.loc[splits["split"].eq("test"), ID_COLUMNS].reset_index(drop=True)
    if not test_ids.equals(expected_ids) or test_skills != skills:
        raise ValueError("Test issue IDs or skill columns differ from the expected set.")
    scores, n_trained_skills = fit_and_score_text(training, test, skills)
    predictions = scores.ge(cutoffs, axis="columns")
    return {
        "partition": "test",
        "split_sha256": forest["split_sha256"],
        "cutoff_selection_sha256": sha256(selection_bytes).hexdigest(),
        "real_training_issues": len(training),
        "test_issues": len(test),
        "scored_skills": len(skills),
        "represented_training_skills": n_trained_skills,
        "common_skills": common_skills,
        "common_cutoff": COMMON_CUTOFF,
        "other_cutoff": OTHER_CUTOFF,
        "forest": score_forest(forest, test, skills),
        "text_classifier": score_predictions(test[skills], predictions, skills),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("data_dir", type=Path, help="Directory with split and validation cutoff result")
    parser.add_argument("forest", type=Path, help="Fitted baseline forest bundle")
    args = parser.parse_args()
    result = evaluate(args.database, args.data_dir, joblib.load(args.forest))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
