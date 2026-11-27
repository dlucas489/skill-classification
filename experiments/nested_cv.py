"""Select cutoffs on inner predictions and pool the untouched outer-fold predictions."""

import argparse
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.nested_predictions import FOLDS, SEED
from experiments.tune_cutoffs import COMMON_FREQUENCY, CUTOFFS
from experiments.validate_baseline import score_predictions


MIN_SUPPORT = 25
MAX_PASSES = 3


def selection_key(hits, flags, positives, forest):
    precision = hits / flags if flags else 0.0
    recall = hits / positives if positives else 0.0
    shortfall = max(0.0, forest["micro_precision"] - precision, forest["micro_recall"] - recall)
    f1 = 2 * hits / (flags + positives) if flags + positives else 0.0
    return -shortfall, f1


def counts(predictions, truth):
    return int(np.count_nonzero(predictions & truth)), int(np.count_nonzero(predictions))


def tune_groups(scores, truth, common, forest):
    positives = int(truth.sum())
    # Pool counts across both groups before computing micro metrics.
    group_counts = []
    for mask in (common, ~common):
        values, actual = scores[mask], truth[mask]
        group_counts.append([counts(values >= cutoff, actual) for cutoff in CUTOFFS])
    best_key = None
    for i, j in product(range(len(CUTOFFS)), repeat=2):
        common_tp, common_flags = group_counts[0][i]
        other_tp, other_flags = group_counts[1][j]
        key = selection_key(common_tp + other_tp, common_flags + other_flags, positives, forest)
        if best_key is None or key > best_key:
            best_key = key
            best_pair = (CUTOFFS[i], CUTOFFS[j])
    return best_pair


def select_group_rule(scores, inner_truth, inner_blocks, forest):
    # Each inner prediction uses prevalence from the block that trained its model.
    common = np.empty_like(inner_truth)
    for held_out in np.unique(inner_blocks):
        rows = inner_blocks == held_out
        common[rows] = inner_truth[~rows].mean(axis=0) >= COMMON_FREQUENCY
    pair = tune_groups(scores, inner_truth, common, forest)
    group_flags = scores >= np.where(common, *pair)
    common_at_refit = inner_truth.mean(axis=0) >= COMMON_FREQUENCY
    return pair, group_flags, np.where(common_at_refit, *pair)


def tune_skills(scores, truth, group_flags, skills, forest):
    """Coordinate search starting at the group cutoffs, retaining them on ties."""
    support = truth.sum(axis=0)
    eligible = (support >= MIN_SUPPORT) & (len(truth) - support >= MIN_SUPPORT)
    positives = int(support.sum())
    hits, flags = counts(group_flags, truth)
    choices = {}
    # Each candidate changes exactly one skill's contribution to the pooled counts.
    candidates = {}
    for j in sorted(np.flatnonzero(eligible), key=lambda j: skills[j]):
        actual = truth[:, j]
        options = {None: counts(group_flags[:, j], actual)}
        options.update({t: counts(scores[:, j] >= t, actual) for t in CUTOFFS})
        candidates[j] = options
    for _ in range(MAX_PASSES):
        changed = False
        for j, options in candidates.items():
            current = choices.get(j)
            old_hits, old_flags = options[current]
            rest_hits, rest_flags = hits - old_hits, flags - old_flags
            best = current
            best_key = selection_key(hits, flags, positives, forest)
            for cutoff, (tp, n_flags) in options.items():
                key = selection_key(rest_hits + tp, rest_flags + n_flags, positives, forest)
                if key > best_key:
                    best, best_key = cutoff, key
            if best != current:
                changed = True
                choices[j] = best
                hits, flags = rest_hits + options[best][0], rest_flags + options[best][1]
        if not changed:
            break
    return {j: t for j, t in choices.items() if t is not None}, int(eligible.sum())


def evaluate(cache):
    fold, truth, skills = cache["fold"], cache["truth"], cache["skills"].tolist()
    inner_scores, inner_forest = cache["inner_scores"], cache["inner_forest"]
    outer_scores = cache["outer_scores"]
    if not np.isfinite(outer_scores).all():
        raise ValueError("Missing outer predictions.")
    actual = pd.DataFrame(truth, columns=skills)
    outer_flags = {
        "forest": cache["outer_forest"],
        "two_cutoffs": np.zeros_like(truth),
        "per_skill": np.zeros_like(truth),
    }
    records = []
    for outer in range(FOLDS):
        train = fold != outer
        inner_truth = truth[train]
        scores = inner_scores[outer, train]
        if not np.isfinite(scores).all() or not np.isnan(inner_scores[outer, ~train]).all():
            raise ValueError("Inner predictions must cover only the outer training rows.")
        inner_actual = actual.loc[train]
        forest = score_predictions(inner_actual, inner_forest[outer, train], skills)
        pair, group_flags, cutoffs = select_group_rule(scores, inner_truth, fold[train], forest)
        overrides, n_eligible = tune_skills(scores, inner_truth, group_flags, skills, forest)

        outer_flags["two_cutoffs"][~train] = outer_scores[~train] >= cutoffs
        inner_skill_flags = group_flags.copy()
        for j, cutoff in overrides.items():
            cutoffs[j] = cutoff
            inner_skill_flags[:, j] = scores[:, j] >= cutoff
        outer_flags["per_skill"][~train] = outer_scores[~train] >= cutoffs
        records.append({
            "outer_fold": outer + 1,
            "training_issues": int(train.sum()),
            "evaluation_issues": int((~train).sum()),
            "common_cutoff": pair[0],
            "other_cutoff": pair[1],
            "eligible_skills": n_eligible,
            "overrides": {skills[j]: cutoff for j, cutoff in overrides.items()},
            "inner_metrics": {
                "forest": forest,
                "two_cutoffs": score_predictions(inner_actual, group_flags, skills),
                "per_skill": score_predictions(inner_actual, inner_skill_flags, skills),
            },
            "outer_metrics": {
                name: score_predictions(actual.loc[~train], flags[~train], skills)
                for name, flags in outer_flags.items()
            },
        })
    return {
        "partitions": ["train", "validation"],
        "split_sha256": str(cache["split_sha256"]),
        "issues": len(truth),
        "scored_skills": len(skills),
        "seed": SEED,
        "outer_folds": FOLDS,
        "inner_folds": FOLDS - 1,
        "min_positives_and_negatives": MIN_SUPPORT,
        "max_coordinate_passes": MAX_PASSES,
        "pooled": {name: score_predictions(actual, flags, skills) for name, flags in outer_flags.items()},
        "fold_results": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    with np.load(args.predictions, allow_pickle=False) as cache:
        result = evaluate(cache)
        assignments = pd.DataFrame({"Repo Name": cache["repos"], "PR #": cache["prs"],
                                    "outer_fold": cache["fold"] + 1})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as tmp:
        metrics = Path(tmp) / "nested_cv.json"
        folds = Path(tmp) / "nested_folds.csv"
        metrics.write_text(json.dumps(result, indent=2) + "\n")
        assignments.to_csv(folds, index=False)
        metrics.replace(args.output_dir / metrics.name)
        folds.replace(args.output_dir / folds.name)
    print(json.dumps(result["pooled"], indent=2))


if __name__ == "__main__":
    main()
