import sqlite3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support

df = pd.read_sql(
    "SELECT * FROM nlbse_tool_competition_data_by_issue",
    sqlite3.connect("skillscope_data.db"),
)
Y = (df.iloc[:, 9:].fillna(0).astype(float) > 0).astype(int)
Y = Y.loc[:, Y.sum(0) > 0]
repos = df["Repo Name"]

train_idx, test_idx = train_test_split(
    df.index, test_size=0.2, random_state=42, stratify=repos
)
Y_train, Y_test = Y.loc[train_idx], Y.loc[test_idx]

global_prev = Y_train.mean()
repo_prev = Y_train.groupby(repos.loc[train_idx]).mean()


def micro(pred):
    p, r, f, _ = precision_recall_fscore_support(
        Y_test.values, pred, average="micro", zero_division=0
    )
    return f"P={p:.3f} R={r:.3f} F1={f:.3f}"


for t in [0.3, 0.4, 0.5, 0.6]:
    global_pred = np.tile((global_prev >= t).values, (len(test_idx), 1)).astype(int)
    repo_pred = (repo_prev.loc[repos.loc[test_idx]].values >= t).astype(int)
    print(f"t={t}  global: {micro(global_pred)}  |  repo: {micro(repo_pred)}")