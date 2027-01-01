"""Train on one malware family, test on every family, and draw a heatmap."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# one capture per family; any file you haven't cleaned yet is skipped
CAPTURES = {
    "Virut": "scenario5", "Menti": "scenario6", "Neris": "scenario9",
    "Rbot": "scenario10", "Sogou": "scenario7", "Murlo": "scenario8",
    "NSIS.ay": "scenario12",
}
numbers = ["Dur", "TotPkts", "TotBytes", "SrcBytes",
           "flows_per_min", "dests_per_min", "ports_per_min"]
words = ["Proto", "State", "Dir"]


def make_model(kind):
    onehot = OneHotEncoder(handle_unknown="ignore")
    if kind == "logistic":
        scale = make_pipeline(FunctionTransformer(np.log1p), StandardScaler())
        prep = make_column_transformer((scale, numbers), (onehot, words))
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    else:
        prep = make_column_transformer((onehot, words), remainder="passthrough")
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                     random_state=42, n_jobs=-1)
    return make_pipeline(prep, clf)


# split every capture once: 75% to train on, 25% to test on
splits = {}
for family, name in CAPTURES.items():
    path = f"{name}_clean.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        splits[family] = train_test_split(
            df, test_size=0.25, stratify=df["is_botnet"], random_state=42)
families = list(splits)

rows = []
for kind in ["logistic", "forest"]:
    for train_family in families:
        train = splits[train_family][0]
        model = make_model(kind).fit(train[numbers + words], train["is_botnet"])
        for test_family in families:
            test = splits[test_family][1]
            pred = model.predict(test[numbers + words])
            truth = test["is_botnet"].to_numpy()
            rows.append({
                "model": kind, "train": train_family, "test": test_family,
                "recall": pred[truth == 1].mean(),
                "false_positive_rate": pred[truth == 0].mean(),
                "botnet_flows": int((truth == 1).sum()),
            })
        print("done:", kind, train_family)

results = pd.DataFrame(rows)
results.to_csv("grid_results.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(12, 11), layout="constrained")
for r, kind in enumerate(["logistic", "forest"]):
    for c, metric in enumerate(["recall", "false_positive_rate"]):
        table = results[results["model"] == kind].pivot(
            index="train", columns="test", values=metric
        ).loc[families, families]
        ax = axes[r, c]
        ax.imshow(table, vmin=0, vmax=1,
                  cmap="Blues" if metric == "recall" else "Reds")
        ax.set_title(f"{kind}: {metric.replace('_', ' ')}")
        ax.set_xticks(range(len(families)), families, rotation=45)
        ax.set_yticks(range(len(families)), families)
        ax.set_xlabel("tested on")
        ax.set_ylabel("trained on")
        for i in range(len(families)):
            for j in range(len(families)):
                v = table.iat[i, j]
                ax.text(j, i, f"{v:.0%}", ha="center", va="center",
                        color="white" if v > 0.5 else "black")

fig.savefig("grid.png", dpi=150)
print(results.round(3).to_string(index=False))