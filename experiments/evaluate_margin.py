"""Select unweighted LR cutoffs on original validation or apply the frozen pair to test."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.make_split import ID_COLUMNS
from experiments.text_classifier import fit_and_score_text, prepare_partition
from experiments.tune_cutoffs import COMMON_FREQUENCY, CUTOFFS, search_cutoffs
from experiments.validate_baseline import score_predictions


PRECISION_MARGIN = 0.01


def evaluate(database, data_dir, partition):
    split_bytes = (data_dir / "issue_splits.csv").read_bytes()
    split_hash = sha256(split_bytes).hexdigest()
    splits = pd.read_csv(BytesIO(split_bytes))
    _, train, skills = prepare_partition(database, splits, "train")
    common = train[skills].mean().ge(COMMON_FREQUENCY)
    common_skills = common.index[common].tolist()
    baseline = json.loads((data_dir / "baseline_validation.json").read_text())
    if baseline["split_sha256"] != split_hash or baseline["partition"] != "validation":
        raise ValueError("Forest validation metrics must use the original split.")
    floors = {
        "micro_precision": baseline["micro_precision"] + PRECISION_MARGIN,
        "micro_recall": baseline["micro_recall"],
    }
    protocol = {
        "split_sha256": split_hash,
        "class_weight": None,
        "precision_margin_pp": PRECISION_MARGIN * 100,
        "validation_floors": floors,
        "real_training_issues": len(train),
        "scored_skills": len(skills),
        "common_min_training_frequency": COMMON_FREQUENCY,
        "common_skills": common_skills,
    }

    if partition == "test":
        selection_bytes = (data_dir / "margin_validation.json").read_bytes()
        selection = json.loads(selection_bytes)
        if selection["partition"] != "validation" or any(selection[k] != v for k, v in protocol.items()):
            raise ValueError("The frozen validation rule differs from this training setup.")
        best = selection["best"]
        if (
            best is None or any(best[k] < v for k, v in floors.items())
            or any(best[k] not in CUTOFFS for k in ("common_cutoff", "other_cutoff"))
        ):
            raise ValueError("The frozen selection must meet both validation floors on the original grid.")
        reference = json.loads((data_dir / "test_results.json").read_text())
        if (
            reference["partition"] != "test" or reference["split_sha256"] != split_hash
            or reference["test_issues"] != splits["split"].eq("test").sum()
            or reference["scored_skills"] != len(skills)
        ):
            raise ValueError("The recorded forest comparison must cover the same test issues and skills.")
    elif partition != "validation":
        raise ValueError("Choose validation or test.")

    ids, held_out, held_out_skills = prepare_partition(database, splits, partition)
    expected = splits.loc[splits["split"].eq(partition), ID_COLUMNS].reset_index(drop=True)
    if skills != held_out_skills or not ids.equals(expected):
        raise ValueError("Scored issue IDs or skills differ from the saved partition.")
    scores, _ = fit_and_score_text(train, held_out, skills, class_weight=None)
    truth = held_out[skills]
    if partition == "validation":
        search = search_cutoffs(scores.to_numpy(), truth, common.to_numpy(), floors)
        if search["best"] is None:
            raise ValueError("No cutoff pair met both validation floors.")
        return {"partition": partition, **protocol, "validation_issues": len(ids), **search}

    cutoffs = np.where(common, best["common_cutoff"], best["other_cutoff"])
    metrics = score_predictions(truth, scores.ge(cutoffs, axis="columns"), skills)
    return {
        "partition": partition,
        "evaluation": "follow-up on previously evaluated test issues",
        **protocol,
        "cutoff_selection_sha256": sha256(selection_bytes).hexdigest(),
        "test_issues": len(ids),
        "common_cutoff": best["common_cutoff"],
        "other_cutoff": best["other_cutoff"],
        "forest": reference["forest"],
        "unweighted_lr": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=("validation", "test"))
    parser.add_argument("database", type=Path)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.database, args.data_dir, args.partition), indent=2))


if __name__ == "__main__":
    main()
