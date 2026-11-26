"""Prepare training-only TF-IDF features and MLSMOTE examples for the SkillScope baseline."""

import argparse
import random
import sqlite3
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from sklearn.neighbors import NearestNeighbors

from competition_baseline import main as baseline
from experiments.make_split import ID_COLUMNS


def load_partition_issues(database, splits, partition):
    keys = pd.MultiIndex.from_frame(splits[ID_COLUMNS])
    if not keys.is_unique or not splits["split"].isin(["train", "validation", "test"]).all():
        raise ValueError("The split must assign each issue ID to exactly one known partition.")

    issue_ids = splits.loc[splits["split"].eq(partition), ID_COLUMNS].reset_index(drop=True)
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db_keys = pd.read_sql_query(
            f'SELECT "Repo Name", "PR #" FROM {baseline.COMPETITION_TABLE}', db
        )
        if not keys.sort_values().equals(pd.MultiIndex.from_frame(db_keys).sort_values()):
            raise ValueError("The split and database contain different issue IDs.")

        # Query text and labels for the selected partition only, in their saved manifest order.
        db.execute("CREATE TEMP TABLE selected_ids (repo TEXT, pr INTEGER, PRIMARY KEY (repo, pr))")
        db.executemany("INSERT INTO selected_ids VALUES (?, ?)", issue_ids.itertuples(index=False, name=None))
        return pd.read_sql_query(
            f'SELECT d.* FROM {baseline.COMPETITION_TABLE} d JOIN selected_ids t '
            'ON d."Repo Name" = t.repo AND d."PR #" = t.pr ORDER BY t.rowid',
            db,
        )


def load_training_issues(database, splits):
    return load_partition_issues(database, splits, "train")


def augment_training(features, labels, seed):
    """Reproduce perform_mlsmote with sparse feature storage and a local RNG."""
    counts = labels.sum(axis=0)
    n_synthetic = int((counts.max() - counts).sum())
    neighbors = NearestNeighbors(n_neighbors=3, metric="euclidean", algorithm="kd_tree")
    neighbors.fit(features)
    _, nearest = neighbors.kneighbors(features)
    rng = random.Random(seed)
    references = np.empty(n_synthetic, dtype=np.intp)
    partners = np.empty(n_synthetic, dtype=np.intp)
    ratios = np.empty(n_synthetic)

    # The organizer samples from all training rows for each label's deficit.
    for i in range(n_synthetic):
        reference = rng.randrange(len(features))
        references[i] = reference
        partners[i] = rng.choice(nearest[reference, 1:])
        ratios[i] = rng.random()

    real = csr_matrix(features)
    base = real[references]
    synthetic = base + (base - real[partners]).multiply(ratios[:, None])
    # A synthetic label is positive when all three neighbors have it.
    agreed_labels = labels[nearest].all(axis=1)
    return vstack([real, synthetic], format="csr"), np.vstack([labels, agreed_labels[references]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("split_csv", type=Path)
    parser.add_argument("output", type=Path, help="Destination .joblib training bundle")
    args = parser.parse_args()

    if args.output.suffix != ".joblib":
        parser.error("Use a .joblib path for the output bundle.")
    split_bytes = args.split_csv.read_bytes()
    splits = pd.read_csv(BytesIO(split_bytes))
    training = load_training_issues(args.database, splits)
    prepared, all_labels = baseline.prepare_dataset(training, label_start_column=None)
    if len(prepared) != len(training):
        raise ValueError("Baseline cleaning dropped training issues. Check the dataset snapshot.")
    features, vectorizer = baseline.extract_text_features(prepared[baseline.TEXT_COLUMNS])
    active_labels, binarizer = baseline.transform_labels(prepared)
    seed = 42
    x_train, y_train = augment_training(features, active_labels.to_numpy(dtype=np.uint8), seed)
    bundle = {
        "X_train": x_train,
        "y_train": y_train,
        "vectorizer": vectorizer,
        "label_names": binarizer.classes_.tolist(),
        "all_label_names": all_labels,
        "real_issue_ids": training[ID_COLUMNS],
        "split_sha256": sha256(split_bytes).hexdigest(),
        "seed": seed,
    }
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        joblib.dump(bundle, temp_path, compress=3)
        temp_path.replace(args.output)
    finally:
        temp_path.unlink(missing_ok=True)

    n_real = len(training)
    print(f"Real training issues: {n_real:,}")
    print(f"Synthetic examples: {x_train.shape[0] - n_real:,}")
    print(f"Augmented training rows: {x_train.shape[0]:,}")
    print(f"TF-IDF features: {x_train.shape[1]:,}; represented training labels: {y_train.shape[1]}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
