"""Select two skill-frequency cutoffs on saved validation scores."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from competition_baseline.main import find_label_columns
from experiments.make_split import ID_COLUMNS
from experiments.prepare_baseline import load_partition_issues
from experiments.validate_baseline import score_predictions


CUTOFFS = tuple(percent / 100 for percent in range(5, 100, 5))
COMMON_FREQUENCY = 0.50


def search_cutoffs(scores, truth, common, baseline):
    best = None
    qualifying = 0
    for common_cutoff, other_cutoff in product(CUTOFFS, repeat=2):
        cutoffs = np.where(common, common_cutoff, other_cutoff)
        predictions = scores >= cutoffs
        metrics = score_predictions(truth, predictions, truth.columns)
        if (
            metrics["micro_precision"] < baseline["micro_precision"]
            or metrics["micro_recall"] < baseline["micro_recall"]
        ):
            continue
        qualifying += 1
        # Ascending grid order breaks exact F1 ties in favor of the first pair.
        if best is None or metrics["micro_f1"] > best["micro_f1"]:
            best = {"common_cutoff": common_cutoff, "other_cutoff": other_cutoff, **metrics}
    return {"pairs_searched": len(CUTOFFS) ** 2, "qualifying_pairs": qualifying, "best": best}


def tune(database, data_dir):
    split_bytes = (data_dir / "issue_splits.csv").read_bytes()
    split_hash = sha256(split_bytes).hexdigest()
    baseline = json.loads((data_dir / "baseline_validation.json").read_text())
    if baseline["partition"] != "validation" or baseline["split_sha256"] != split_hash:
        raise ValueError("Forest metrics must come from validation on the same split.")

    splits = pd.read_csv(BytesIO(split_bytes))
    training = load_partition_issues(database, splits, "train")
    skills = find_label_columns(training, label_start_column=None)
    common = training[skills].gt(0).mean().ge(COMMON_FREQUENCY)
    validation = load_partition_issues(database, splits, "validation")
    truth = validation.set_index(ID_COLUMNS, verify_integrity=True)[skills].gt(0)

    score_bytes = (data_dir / "text_validation_scores.csv").read_bytes()
    scores = pd.read_csv(BytesIO(score_bytes), float_precision="round_trip")
    scores = scores.set_index(ID_COLUMNS, verify_integrity=True)
    if not scores.index.sort_values().equals(truth.index.sort_values()):
        raise ValueError("Saved scores must cover exactly the validation issue IDs.")
    if not scores.columns.sort_values().equals(truth.columns.sort_values()):
        raise ValueError("Saved scores must cover exactly the source skill columns.")
    scores = scores.loc[truth.index, skills]
    if not (scores.ge(0) & scores.le(1)).all().all():
        raise ValueError("Saved scores must be finite and between zero and one.")

    return {
        "partition": "validation",
        "split_sha256": split_hash,
        "scores_sha256": sha256(score_bytes).hexdigest(),
        "real_training_issues": len(training),
        "validation_issues": len(truth),
        "scored_skills": len(skills),
        "common_min_training_frequency": COMMON_FREQUENCY,
        "common_skills": common.index[common].tolist(),
        "min_micro_precision": baseline["micro_precision"],
        "min_micro_recall": baseline["micro_recall"],
        **search_cutoffs(scores.to_numpy(), truth, common.to_numpy(), baseline),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("data_dir", type=Path, help="Directory with split, forest metrics and scores")
    args = parser.parse_args()
    print(json.dumps(tune(args.database, args.data_dir), indent=2))


if __name__ == "__main__":
    main()
