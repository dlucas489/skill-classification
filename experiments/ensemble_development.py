"""Cache leakage-controlled text predictions for the existing grouped development folds."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from experiments.ensemble_model import calibrated_scores
from experiments.make_split import ID_COLUMNS
from experiments.nested_predictions import FOLDS, load_development, make_folds


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def score_key(power, method):
    return f"{power:g}_{method}"


def build_cache(database, data, forest_file, output, jobs):
    split_file, fold_file = data / "issue_splits.csv", data / "nested_folds.csv"
    issues, prepared, skills = load_development(database, pd.read_csv(split_file))
    fold = make_folds(issues, prepared)
    manifest = pd.read_csv(fold_file).sort_values(ID_COLUMNS).reset_index(drop=True)
    if not manifest[ID_COLUMNS].equals(issues[ID_COLUMNS]) or not np.array_equal(fold + 1, manifest.outer_fold):
        raise ValueError("Development issues disagree with the saved fold assignments.")
    truth = prepared[skills].to_numpy(dtype=bool)
    arrays = dict(split_sha256=digest(split_file), folds_sha256=digest(fold_file),
                  database_sha256=digest(database), skills=skills, fold=fold, truth=truth)
    with np.load(forest_file, allow_pickle=False) as cache:
        expected = {"fold": fold, "truth": truth, "skills": skills, "split_sha256": arrays["split_sha256"],
                    "repos": issues["Repo Name"], "prs": issues["PR #"]}
        if any(not np.array_equal(cache[k], value) for k, value in expected.items()):
            raise ValueError("Forest cache does not match the issue IDs, targets, skills or folds.")
        arrays.update(outer_forest=cache["outer_forest"], inner_forest=cache["inner_forest"])
    for block in range(FOLDS):
        inside = fold == block
        print(f"Fitting calibrators and LR inside development block {block + 1}/{FOLDS}", flush=True)
        inner = calibrated_scores(prepared.loc[inside], issues.loc[inside], prepared.loc[~inside],
                                  issues.loc[~inside], skills, jobs=jobs)
        print(f"Fitting outer models for development fold {block + 1}/{FOLDS}", flush=True)
        outer = calibrated_scores(prepared.loc[~inside], issues.loc[~inside], prepared.loc[inside],
                                  issues.loc[inside], skills, jobs=jobs)
        for key in inner:
            name = score_key(*key)
            if block == 0:
                arrays["outer_" + name] = np.full(truth.shape, np.nan, dtype=np.float32)
                arrays["inner_" + name] = np.full((FOLDS, *truth.shape), np.nan, dtype=np.float32)
            arrays["outer_" + name][inside] = outer[key]
            for holdout in range(FOLDS):
                if block != holdout:
                    rows = ~inside & (fold != holdout)
                    arrays["inner_" + name][holdout, rows] = inner[key][fold[~inside] != holdout]
    if output.suffix != ".npz":
        raise ValueError("Choose a .npz path for the development score cache.")
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "data_dir", "forest_cache", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    build_cache(args.database, args.data_dir, args.forest_cache, args.output, args.jobs)


if __name__ == "__main__":
    main()
