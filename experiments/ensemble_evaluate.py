"""Freeze an ensemble on original validation or score the frozen rule on original test."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd

from experiments.ensemble_development import digest
from experiments.ensemble_model import calibrated_scores
from experiments.ensemble_policy import (
    CUTOFFS, additions, anchor_multiplier, apply_anchor, choose_cutoffs, ensemble, metrics, write_json,
)
from experiments.text_classifier import prepare_partition
from experiments.validate_baseline import load_forest_split


def paired_intervals(held, truth, forest, flags):
    """Descriptive paired 95% bootstrap intervals for metric differences on this split."""
    groups = held.groupby(["issue text", "issue description"], sort=False).ngroup().to_numpy()
    counts = [truth.sum(axis=1), forest.sum(axis=1), (forest & truth).sum(axis=1),
              flags.sum(axis=1), (flags & truth).sum(axis=1)]
    totals = np.column_stack([np.bincount(groups, weights=x) for x in counts])
    rng = np.random.default_rng(42)
    n = len(totals)
    samples = rng.multinomial(n, np.full(n, 1 / n), size=2500) @ totals
    actual, n_forest, tp_forest, n_ensemble, tp_ensemble = samples.T
    def ratios(correct, predicted):
        return np.stack([correct / np.maximum(predicted, 1), correct / np.maximum(actual, 1),
                         2 * correct / np.maximum(predicted + actual, 1)])
    difference = ratios(tp_ensemble, n_ensemble) - ratios(tp_forest, n_forest)
    return {name: np.quantile(values * 100, [.025, .975]).tolist()
            for name, values in zip(("micro_precision", "micro_recall", "micro_f1"), difference)}


def evaluate(partition, database, data, forest_path, jobs, predictions_path=None):
    model = joblib.load(forest_path)
    split_file = data / "issue_splits.csv"
    splits = load_forest_split(model, split_file)
    cv_file = data / "ensemble_cv.json"
    cv = json.loads(cv_file.read_text())
    fingerprints = dict(database_sha256=digest(database), split_sha256=digest(split_file),
                        folds_sha256=digest(data / "nested_folds.csv"))
    if any(cv[k] != v for k, v in fingerprints.items()):
        raise ValueError("Development selection was made on different data.")
    rule = cv["selected"]
    power, method, target = rule["power"], rule["calibration"], rule["target"]
    fingerprints.update(development_sha256=digest(cv_file), forest_sha256=digest(forest_path))
    validation_file = data / "ensemble_validation.json"
    if partition == "test":
        frozen = json.loads(validation_file.read_text())
        if (frozen["partition"] != "validation" or frozen["fingerprints"] != fingerprints
                or frozen["rule"] != rule or len(frozen["cutoffs"]) != 2
                or not all(t in CUTOFFS for t in frozen["cutoffs"])):
            raise ValueError("Frozen selection differs from the experiment inputs.")
        cutoffs = frozen["cutoffs"]
    ids, train, skills = prepare_partition(database, splits, "train")
    held_ids, held, held_skills = prepare_partition(database, splits, partition)
    if held_skills != skills or model["all_label_names"] != skills:
        raise ValueError("Forest and LR must score the same skills in the same order.")
    truth = held[skills].to_numpy(dtype=bool)
    text = held["issue text"] + " " + held["issue description"]
    predictions = model["forest"].predict(model["vectorizer"].transform(text))
    forest = pd.DataFrame(predictions, columns=model["label_names"]).reindex(
        columns=skills, fill_value=0).to_numpy(dtype=bool)
    baseline = metrics(truth, forest)
    if partition == "validation":
        reference = json.loads((data / "baseline_validation.json").read_text())
    else:
        reference = json.loads((data / "test_results.json").read_text())["forest"]
    for count in ("true_positives", "false_positives", "false_negatives"):
        if reference[count] != baseline[count]:
            raise ValueError("Forest predictions differ from the published comparison.")
    scores = calibrated_scores(train, ids, held, held_ids, skills, (power,), jobs, (method,))[power, method]
    scores = scores.astype(np.float32)
    if rule["anchored"]:
        scores = apply_anchor(scores, anchor_multiplier(train[skills].to_numpy(), forest))
    common = train[skills].mean(axis=0).to_numpy() >= .5
    if partition == "validation":
        cutoffs = choose_cutoffs(scores, truth, forest, common, target)
    flags = ensemble(scores, forest, common, cutoffs)
    output = dict(partition=partition, issues=len(held), skills=len(skills), training_issues=len(train),
                  rule=rule, cutoffs=list(cutoffs), fingerprints=fingerprints, forest=baseline,
                  ensemble=metrics(truth, flags), additions=additions(truth, forest, flags))
    if partition == "test":
        output.update(selection_sha256=digest(validation_file),
                      evaluation="Follow-up on previously examined test issues",
                      paired_95pct_difference_pp=paired_intervals(held, truth, forest, flags))
    if predictions_path:
        frame = pd.concat([held_ids.reset_index(drop=True),
                           pd.DataFrame(flags.astype(np.uint8), columns=skills)], axis=1)
        with NamedTemporaryFile(dir=predictions_path.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            frame.to_csv(tmp, index=False)
            tmp.replace(predictions_path)
        finally:
            tmp.unlink(missing_ok=True)
        output["predictions_sha256"] = digest(predictions_path)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("partition", choices=["validation", "test"])
    for name in ("database", "data_dir", "forest", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--predictions", type=Path, help="Save issue identifiers and 217 binary skill flags")
    args = p.parse_args()
    result = evaluate(args.partition, args.database, args.data_dir, args.forest, args.jobs, args.predictions)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))
