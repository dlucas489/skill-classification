"""Choose additions to a fixed random forest at a required marginal precision."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from experiments.ensemble_development import score_key
from experiments.ensemble_model import WEIGHTS, CALIBRATIONS
from experiments.nested_predictions import FOLDS


PRECISION_TARGETS = (.80, .825, .85, .875, .90, .95)
# 1.01 explicitly disables additions from either frequency group.
CUTOFFS = np.r_[np.arange(10, 100) / 100., 1.01]
MIN_ADDITIONS = 20


def write_json(path, result):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def metrics(truth, flags):
    tp = int(np.count_nonzero(truth & flags))
    size, actual = int(flags.sum()), int(truth.sum())
    return dict(true_positives=tp, false_positives=size-tp, false_negatives=actual-tp,
                micro_precision=tp / size if size else 0., micro_recall=tp / actual if actual else 0.,
                micro_f1=2 * tp / (size + actual) if size + actual else 0.)


def ensemble(scores, forest, common, cutoffs):
    return forest | (scores >= np.where(common, *cutoffs))


def anchor_multiplier(training_truth, predicted_forest):
    """Discount the LR evidence required for skills associated with a forest flag."""
    labels = training_truth.astype(float)
    counts = labels.sum(axis=0)
    prior = (counts + 1) / (len(labels) + 2)
    conditional = (labels.T @ labels + 30 * prior) / (counts[:, None] + 30)
    odds_lift = (conditional / (1 - conditional)) / (prior / (1 - prior))
    # No self boost, no boost from an infrequent anchor, and at most triple the LR odds.
    np.fill_diagonal(odds_lift, 1.)
    odds_lift[counts < 15] = 1.
    factors = np.sqrt(np.clip(odds_lift, 1., 9.))
    result = np.ones(predicted_forest.shape)
    for j in np.flatnonzero(predicted_forest.any(axis=0)):
        rows = predicted_forest[:, j]
        result[rows] = np.maximum(result[rows], factors[j])
    return result


def apply_anchor(scores, multipliers):
    odds_numerator = scores * multipliers
    return odds_numerator / (1. - scores + odds_numerator)


def additions(truth, forest, flags):
    if np.any(forest & ~flags):
        raise ValueError("Conservative ensemble dropped a forest prediction.")
    extra = flags & ~forest
    size, hits = int(extra.sum()), int((extra & truth).sum())
    return dict(predictions=size, correct=hits, precision=hits / size if size else None)


def counts_at_cutoffs(values, actual):
    # Each score contributes to its bin and all lower thresholds.
    bins = np.searchsorted(CUTOFFS, values.astype(float), side="right")
    counts = np.bincount(bins, minlength=len(CUTOFFS)+1)
    hits = np.bincount(bins[actual], minlength=len(CUTOFFS)+1)
    return counts[:0:-1].cumsum()[::-1], hits[:0:-1].cumsum()[::-1]


def choose_cutoffs(scores, truth, forest, common, precision_target):
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete tuning predictions.")
    groups = []
    for group in (common, ~common):
        mask = ~forest & group
        groups.append(counts_at_cutoffs(scores[mask], truth[mask]))
    (nc, tc), (no, to) = groups
    counts, hits = nc[:, None] + no, tc[:, None] + to
    base = metrics(truth, forest)
    precision_floor = max(precision_target, base["micro_precision"])
    eligible = ((counts >= MIN_ADDITIONS) & (hits >= precision_floor * counts)) | (counts == 0)
    f1 = 2 * (hits + base["true_positives"]) / np.maximum(1, truth.sum() + forest.sum() + counts)
    f1[~eligible] = -1.
    # Prefer conservative cutoffs on ties, especially when a group contributed no tuning flags.
    pos = np.unravel_index(np.argmax(f1[::-1, ::-1]), f1.shape)
    return tuple(float(CUTOFFS[-1-i]) for i in pos)


def common_by_inner_fit(truth, fold):
    common = np.zeros_like(truth)
    for block in np.unique(fold):
        common[fold == block] = truth[fold != block].mean(axis=0) >= .5
    return common


def selection_rank(row):
    m = row["pooled"]
    return (min(0., min(row["fold_precision_gains"])), m["micro_f1"], m["micro_precision"],
            m["micro_recall"], row["target"])


def evaluate(path):
    with np.load(path, allow_pickle=False) as data:
        fold, truth = data["fold"], data["truth"]
        outer_forest, inner_forest = data["outer_forest"], data["inner_forest"]
        forest = metrics(truth, outer_forest)
        forest_folds = [metrics(truth[fold == k], outer_forest[fold == k]) for k in range(FOLDS)]
        outer_anchor = np.ones(truth.shape)
        inner_anchor = np.ones(inner_forest.shape)
        common = {}
        for k in range(FOLDS):
            tr = fold != k
            outer_anchor[~tr] = anchor_multiplier(truth[tr], outer_forest[~tr])
            common[k] = common_by_inner_fit(truth[tr], fold[tr])
            for hold in np.unique(fold[tr]):
                # Fit associations on the same block as the model that produced these flags.
                rows = fold == hold
                inner_anchor[k, rows] = anchor_multiplier(truth[tr & ~rows], inner_forest[k, rows])
        records = []
        for power in WEIGHTS:
            for method in CALIBRATIONS:
                key = score_key(power, method)
                inner, outer = data["inner_"+key], data["outer_"+key]
                if not np.isfinite(outer).all():
                    raise ValueError("Incomplete outer predictions.")
                for anchored in (False, True):
                    tuned_inner = apply_anchor(inner, inner_anchor) if anchored else inner
                    tuned_outer = apply_anchor(outer, outer_anchor) if anchored else outer
                    records.extend(evaluate_targets(power, method, anchored, tuned_inner, tuned_outer, fold,
                                                    truth, inner_forest, outer_forest, common, forest_folds))
        eligible = [r for r in records if 0 < r["power"] < 1 and r["calibration"] != "raw"
                    and r["target"] >= .85]
        winner = max(eligible, key=selection_rank)
        return dict(issues=len(truth), skills=truth.shape[1], split_sha256=str(data["split_sha256"]),
                    folds_sha256=str(data["folds_sha256"]), database_sha256=str(data["database_sha256"]),
                    forest=forest, forest_folds=forest_folds,
                    selected={k:winner[k] for k in ("power","calibration","target","anchored")},
                    candidates=records)


def evaluate_targets(power, method, anchored, inner, outer, fold, truth, inner_forest, outer_forest,
                     common, forest_folds):
    records = []
    for target in PRECISION_TARGETS:
        flags = np.zeros_like(truth)
        folds = []
        for k in range(FOLDS):
            tr = fold != k
            cutoffs = choose_cutoffs(inner[k, tr], truth[tr], inner_forest[k, tr], common[k], target)
            flags[~tr] = ensemble(outer[~tr], outer_forest[~tr], truth[tr].mean(axis=0) >= .5, cutoffs)
            folds.append(dict(fold=k+1, cutoffs=cutoffs, metrics=metrics(truth[~tr], flags[~tr])))
        gains = [f["metrics"]["micro_precision"] - b["micro_precision"]
                 for f, b in zip(folds, forest_folds)]
        records.append(dict(power=power, calibration=method, anchored=anchored, target=target,
                            pooled=metrics(truth, flags), additions=additions(truth, outer_forest, flags),
                            fold_precision_gains=gains, folds=folds))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.cache)
    write_json(args.output, report)
    print(report["selected"])
