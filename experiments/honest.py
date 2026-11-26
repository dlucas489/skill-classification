import sqlite3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import precision_recall_fscore_support

df = pd.read_sql(
    "SELECT * FROM nlbse_tool_competition_data_by_issue",
    sqlite3.connect("skillscope_data.db"),
)
Y = (df.iloc[:, 9:].fillna(0).astype(float) > 0).astype(int)
Y = Y.loc[:, Y.sum(0) > 0]
text = df["issue text"].fillna("") + " " + df["issue description"].fillna("")

train_idx, test_idx = train_test_split(
    df.index, test_size=0.2, random_state=42, stratify=df["Repo Name"]
)
Y_train, Y_test = Y.loc[train_idx].values, Y.loc[test_idx].values

vectorizer = TfidfVectorizer(max_features=1000)
X_train = vectorizer.fit_transform(text.loc[train_idx])
X_test = vectorizer.transform(text.loc[test_idx])


def micro(pred):
    p, r, f, _ = precision_recall_fscore_support(
        Y_test, pred, average="micro", zero_division=0
    )
    return f"P={p:.3f} R={r:.3f} F1={f:.3f}"


rf = RandomForestClassifier(random_state=42, n_jobs=-1).fit(X_train, Y_train)
print("RF honest:     ", micro(rf.predict(X_test)))

lr = OneVsRestClassifier(
    LogisticRegression(max_iter=1000, class_weight="balanced"), n_jobs=-1
).fit(X_train, Y_train)
print("LogReg honest: ", micro(lr.predict(X_test)))