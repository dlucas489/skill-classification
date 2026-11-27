"""Fit the forest and text classifier for grouped, nested development cross-validation."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from competition_baseline import main as organizer
from experiments.fit_baseline import fit_forest
from experiments.make_split import ID_COLUMNS
from experiments.prepare_baseline import augment_training, load_partition_issues
from experiments.text_classifier import fit_and_score_text


FOLDS = 3
SEED = 42


def make_folds(issues, prepared):
    text = prepared["issue text"] + " " + prepared["issue description"]
    groups = pd.DataFrame({"text": text, "repo": issues["Repo Name"]}).drop_duplicates("text")
    group_fold = np.empty(len(groups), dtype=int)
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, held_out) in enumerate(splitter.split(groups, groups["repo"])):
        group_fold[held_out] = fold
    return text.map(pd.Series(group_fold, index=groups["text"])).to_numpy()


def fit_models(train, held_out, skills, jobs):
    scores, _ = fit_and_score_text(train, held_out, skills)
    features, vectorizer = organizer.extract_text_features(train[organizer.TEXT_COLUMNS])
    targets, _ = organizer.transform_labels(train)
    features, labels = augment_training(features, targets.to_numpy(dtype=np.uint8), SEED)
    forest = fit_forest({"X_train": features, "y_train": labels}, jobs)
    text = held_out["issue text"] + " " + held_out["issue description"]
    predictions = pd.DataFrame(forest.predict(vectorizer.transform(text)), columns=targets.columns)
    return scores.to_numpy(), predictions.reindex(columns=skills, fill_value=0).to_numpy(dtype=bool)


def load_development(database, splits):
    partitions = [load_partition_issues(database, splits, part) for part in ("train", "validation")]
    issues = pd.concat(partitions, ignore_index=True)
    issues = issues.sort_values(ID_COLUMNS).reset_index(drop=True)
    prepared, skills = organizer.prepare_dataset(issues, label_start_column=None)
    if not prepared.index.equals(issues.index):
        raise ValueError("Cleaning dropped development issues.")
    return issues, prepared, skills


def generate(database, split_csv, jobs):
    split_bytes = split_csv.read_bytes()
    splits = pd.read_csv(BytesIO(split_bytes))
    issues, prepared, skills = load_development(database, splits)
    fold = make_folds(issues, prepared)
    truth = prepared[skills].to_numpy(dtype=bool)
    outer_scores = np.full(truth.shape, np.nan)
    outer_forest = np.zeros_like(truth)
    inner_scores = np.full((FOLDS, *truth.shape), np.nan)
    inner_forest = np.zeros(inner_scores.shape, dtype=bool)

    for block in range(FOLDS):
        print(f"Inner fit {block + 1}/{FOLDS}", flush=True)
        in_block = fold == block
        scores, flags = fit_models(prepared.loc[in_block], prepared.loc[~in_block], skills, jobs)
        # A model trained on A scores B for outer fold C, and C for outer fold B.
        for outer in range(FOLDS):
            if outer != block:
                inner_holdout = ~in_block & (fold != outer)
                other_block_rows = fold[~in_block] != outer
                inner_scores[outer, inner_holdout] = scores[other_block_rows]
                inner_forest[outer, inner_holdout] = flags[other_block_rows]

        print(f"Outer fit {block + 1}/{FOLDS}", flush=True)
        outer_scores[in_block], outer_forest[in_block] = fit_models(
            prepared.loc[~in_block], prepared.loc[in_block], skills, jobs
        )
    return {
        "split_sha256": sha256(split_bytes).hexdigest(),
        "fold": fold,
        "skills": np.array(skills),
        "repos": issues["Repo Name"].to_numpy(dtype=str),
        "prs": issues["PR #"].to_numpy(),
        "truth": truth,
        "inner_scores": inner_scores,
        "inner_forest": inner_forest,
        "outer_scores": outer_scores,
        "outer_forest": outer_forest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("split_csv", type=Path)
    parser.add_argument("output", type=Path, help="Local .npz file of out-of-fold predictions")
    parser.add_argument("--jobs", type=int, default=4, help="Concurrent forest trees")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("Use a .npz path for predictions.")
    predictions = generate(args.database, args.split_csv, args.jobs)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as output:
            np.savez_compressed(output, **predictions)
        path.replace(args.output)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
