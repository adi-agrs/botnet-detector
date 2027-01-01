"""Step 3, development: train on all families but one, test on the one left out."""
import os

import pandas as pd

# reuse make_model, CAPTURES and the column lists from grid.py without rerunning the grid
exec(open("grid.py").read().split("# split every capture")[0])

all_numbers = list(numbers)
no_counts = [c for c in all_numbers if not c.endswith("_per_min")]

data = {}
for family, name in CAPTURES.items():
    if os.path.exists(f"{name}_clean.csv"):
        data[family] = pd.read_csv(f"{name}_clean.csv")


def sample(df):
    """At most 5,000 flows per class, so big captures don't drown out small ones."""
    return pd.concat([g.sample(min(len(g), 5000), random_state=42)
                      for _, g in df.groupby("is_botnet")])


rows = []
for held_out, test in data.items():
    train = pd.concat([sample(d) for f, d in data.items() if f != held_out])
    for features, cols in [("with counts", all_numbers), ("no counts", no_counts)]:
        numbers = cols  # make_model reads this list
        for kind in ["logistic", "forest"]:
            model = make_model(kind).fit(train[cols + words], train["is_botnet"])
            pred = model.predict(test[cols + words])
            rows.append({
                "held_out": held_out, "model": f"{kind}, {features}",
                "recall": pred[test["is_botnet"] == 1].mean(),
                "fpr": pred[test["is_botnet"] == 0].mean(),
            })
    print("done:", held_out)

results = pd.DataFrame(rows)
results.to_csv("combined_dev.csv", index=False)
print("\nRECALL on the family left out")
print(results.pivot(index="held_out", columns="model", values="recall").round(2).to_string())
print("\nAVERAGES")
print(results.groupby("model")[["recall", "fpr"]].mean().round(3).to_string())