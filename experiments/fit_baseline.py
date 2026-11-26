"""Fit the organizer's random forest to the saved training bundle."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from joblib import parallel_config

from competition_baseline import main as organizer


def fit_forest(bundle, jobs):
    # Each tree gets its seed from the organizer's random_state=42, independent of scheduling.
    with parallel_config(backend="threading", n_jobs=jobs):
        return organizer.train_random_forest(bundle["X_train"], bundle["y_train"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_bundle", type=Path)
    parser.add_argument("model_output", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="Number of trees to fit concurrently")
    args = parser.parse_args()
    if args.model_output.suffix != ".joblib":
        parser.error("Use a .joblib path for the model output.")
    if args.training_bundle.resolve() == args.model_output.resolve():
        parser.error("The model output must be separate from the training bundle.")

    bundle = joblib.load(args.training_bundle)
    print(f"Fitting 100 trees on {len(bundle['y_train']):,} rows...", flush=True)
    forest = fit_forest(bundle, args.jobs)
    model = {
        "forest": forest,
        "vectorizer": bundle["vectorizer"],
        "label_names": bundle["label_names"],
        "all_label_names": bundle["all_label_names"],
        "real_issue_ids": bundle["real_issue_ids"],
        "split_sha256": bundle["split_sha256"],
        "training_rows": len(bundle["y_train"]),
    }
    with NamedTemporaryFile(dir=args.model_output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        joblib.dump(model, temp_path, compress=3)
        temp_path.replace(args.model_output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved {len(forest.estimators_)} fitted trees to {args.model_output}")


if __name__ == "__main__":
    main()
