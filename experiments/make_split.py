"""Split the v2 issues by repository, keeping exact title/description pairs together."""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ID_COLUMNS = ["Repo Name", "PR #"]
TEXT_COLUMNS = ["issue text", "issue description"]


def make_split(issues):
    if issues[ID_COLUMNS].isna().any().any() or issues.duplicated(ID_COLUMNS).any():
        raise ValueError("Each issue needs a unique repository and PR number.")
    issues = issues.fillna({column: "" for column in TEXT_COLUMNS})

    # One entry per distinct text pair for the draw. All members are restored below.
    groups = issues.drop_duplicates(TEXT_COLUMNS)
    development, test = train_test_split(
        groups, test_size=0.20, stratify=groups["Repo Name"], random_state=42
    )
    train, validation = train_test_split(
        development, test_size=0.25, stratify=development["Repo Name"], random_state=42
    )
    group_splits = pd.concat([
        train[TEXT_COLUMNS].assign(split="train"),
        validation[TEXT_COLUMNS].assign(split="validation"),
        test[TEXT_COLUMNS].assign(split="test"),
    ])
    assigned = issues.merge(group_splits, on=TEXT_COLUMNS, how="left", validate="many_to_one")

    # Expanding the v2 groups leaves test one over target and validation one under.
    # Draw a singleton from the repository whose holdout counts differ the most.
    counts = pd.crosstab(assigned["Repo Name"], assigned["split"])
    surplus = counts["test"] - counts["validation"]
    if surplus.sum() == 2:
        unique_text = ~assigned.duplicated(TEXT_COLUMNS, keep=False)
        candidates = assigned.loc[assigned["split"].eq("test") & unique_text]
        gaps = candidates["Repo Name"].map(surplus)
        eligible = candidates.loc[gaps.eq(gaps.max()) & gaps.gt(0)]
        if not eligible.empty:
            chosen = eligible.sample(n=1, random_state=42)
            assigned.loc[chosen.index, "split"] = "validation"

    return assigned[[*ID_COLUMNS, "split"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="Path to skillscope_data_v2.db")
    parser.add_argument("output", type=Path, help="Destination CSV for issue assignments")
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        issues = pd.read_sql_query(
            'SELECT "Repo Name", "PR #", "issue text", "issue description" '
            'FROM nlbse_tool_competition_data_by_issue ORDER BY "Repo Name", "PR #"',
            db,
        )
    make_split(issues).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
