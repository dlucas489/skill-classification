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
