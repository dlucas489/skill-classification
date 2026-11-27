"""Compare unweighted LR with the saved grouped-CV forest and balanced two-cutoff LR."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.make_split import ID_COLUMNS
from experiments.nested_cv import select_group_rule
from experiments.nested_predictions import FOLDS, load_development, make_folds
from experiments.text_classifier import fit_and_score_text
from experiments.validate_baseline import score_predictions


def unweighted_fold(training, held_out, skills, inner_blocks, forest, *, require_floors=False):
    truth = training[skills]
    inner_scores = np.full(truth.shape, np.nan)
    for block in np.unique(inner_blocks):
        rows = inner_blocks == block
        scores, _ = fit_and_score_text(training.loc[~rows], training.loc[rows], skills,
                                       class_weight=None)
        inner_scores[rows] = scores.to_numpy()
    pair, inner_flags, cutoffs = select_group_rule(
        inner_scores, truth.to_numpy(dtype=bool), inner_blocks, forest
    )
    inner = score_predictions(truth, inner_flags, skills)
    if require_floors and any(inner[key] < forest[key] for key in ("micro_precision", "micro_recall")):
        raise ValueError(f"No cutoff pair meets both inner floors: {forest}")
    scores, _ = fit_and_score_text(training, held_out, skills, class_weight=None)
    return pair, inner, scores.ge(cutoffs, axis="columns")


def compare(database, data_dir, *, precision_margin_pp=None):
    if precision_margin_pp is not None and not 0 <= precision_margin_pp <= 100:
        raise ValueError("Precision margin must be between 0 and 100 percentage points.")
    split_bytes = (data_dir / "issue_splits.csv").read_bytes()
    reference = json.loads((data_dir / "nested_cv.json").read_text())
    if reference["split_sha256"] != sha256(split_bytes).hexdigest():
        raise ValueError("The saved forest results use a different development split.")
    issues, prepared, skills = load_development(database, pd.read_csv(BytesIO(split_bytes)))
    fold_bytes = (data_dir / "nested_folds.csv").read_bytes()
    assignments = pd.read_csv(BytesIO(fold_bytes)).sort_values(ID_COLUMNS).reset_index(drop=True)
    fold = assignments["outer_fold"].to_numpy()
    if not assignments[ID_COLUMNS].equals(issues[ID_COLUMNS]) or not np.array_equal(
        fold, make_folds(issues, prepared) + 1
    ):
        raise ValueError("Saved fold assignments differ from the grouped development folds.")
    records = reference["fold_results"]
    if sorted(row["outer_fold"] for row in records) != list(range(1, FOLDS + 1)):
        raise ValueError("Reference metrics must cover each outer fold once.")

    predictions = np.zeros((len(prepared), len(skills)), dtype=bool)
    results = []
    for row in records:
        outer = row["outer_fold"]
        train = fold != outer
        if train.sum() != row["training_issues"] or (~train).sum() != row["evaluation_issues"]:
            raise ValueError("Reference metrics and fold assignments have different issue counts.")
        forest = row["inner_metrics"]["forest"]
        floors = {
            "micro_precision": forest["micro_precision"] + (precision_margin_pp or 0.0) / 100,
            "micro_recall": forest["micro_recall"],
        }
        pair, inner, flags = unweighted_fold(
            prepared.loc[train], prepared.loc[~train], skills, fold[train], floors,
            require_floors=precision_margin_pp is not None,
        )
        predictions[~train] = flags.to_numpy()
        results.append({
            "outer_fold": outer,
            "training_issues": row["training_issues"],
            "evaluation_issues": row["evaluation_issues"],
            "common_cutoff": pair[0],
            "other_cutoff": pair[1],
            "inner_metrics": inner,
            "outer_metrics": score_predictions(prepared.loc[~train, skills], flags, skills),
        })
        if precision_margin_pp is not None:
            results[-1]["inner_floors"] = floors

    report = {
        "partitions": ["train", "validation"],
        "split_sha256": reference["split_sha256"],
        "folds_sha256": sha256(fold_bytes).hexdigest(),
        "issues": len(prepared),
        "scored_skills": len(skills),
        "outer_folds": FOLDS,
        "inner_folds": FOLDS - 1,
        "pooled": {
            "forest": reference["pooled"]["forest"],
            "balanced_lr_two_cutoffs": reference["pooled"]["two_cutoffs"],
            "unweighted_lr_two_cutoffs": score_predictions(prepared[skills], predictions, skills),
        },
        "unweighted_folds": results,
    }
    if precision_margin_pp is not None:
        report["inner_precision_margin_pp"] = precision_margin_pp
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("data_dir", type=Path, help="Directory with the split, folds and nested_cv.json")
    parser.add_argument("--precision-margin-pp", type=float,
                        help="Require this many percentage points above inner forest precision and keep its recall floor")
    args = parser.parse_args()
    print(json.dumps(compare(args.database, args.data_dir, precision_margin_pp=args.precision_margin_pp), indent=2))


if __name__ == "__main__":
    main()
