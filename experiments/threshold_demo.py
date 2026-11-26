"""Show how two decision thresholds affect the Logging skill on validation issues."""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split


def issue_text(frame):
    return frame["issue text"].fillna("") + " " + frame["issue description"].fillna("")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="Path to the v2 SQLite database")
    args = parser.parse_args()

    query = """
        SELECT "Repo Name", "PR #", "issue text", "issue description", "Logging"
        FROM nlbse_tool_competition_data_by_issue
        ORDER BY "Repo Name", "PR #"
    """
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        issues = pd.read_sql_query(query, db)

    development, _ = train_test_split(
        issues, test_size=0.20, stratify=issues["Repo Name"], random_state=42
    )
    train, validation = train_test_split(
        development, test_size=0.25, stratify=development["Repo Name"], random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=1000)
    features = vectorizer.fit_transform(issue_text(train))
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(features, train["Logging"].gt(0))
    scores = model.predict_proba(vectorizer.transform(issue_text(validation)))[:, 1]

    print(f"Skill: Logging | Training issues: {len(train)} | Validation issues: {len(validation)}")
    print("cutoff   correct flags   false alarms   missed   precision   recall")
    for threshold in (0.50, 0.35):
        _, fp, fn, tp = confusion_matrix(
            validation["Logging"].gt(0), scores >= threshold, labels=[False, True]
        ).ravel()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        print(f"{threshold:6.2f} {tp:15d} {fp:14d} {fn:8d} {precision:11.1%} {recall:8.1%}")


if __name__ == "__main__":
    main()
