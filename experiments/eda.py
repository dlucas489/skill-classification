import sqlite3
import pandas as pd

df = pd.read_sql(
    "SELECT * FROM nlbse_tool_competition_data_by_issue",
    sqlite3.connect("skillscope_data.db"),
)
Y = (df.iloc[:, 9:].fillna(0).astype(float) > 0).astype(int)

print("issues:", len(Y))
print("avg labels per issue:", round(Y.sum(1).mean(), 1))
print("labels never positive:", int((Y.sum(0) == 0).sum()))
print("\nTop 15 labels by prevalence:")
print(Y.mean().sort_values(ascending=False).head(15).round(3))