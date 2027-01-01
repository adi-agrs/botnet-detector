"""Step 3, final test: run once on captures never used before (1, 3, 4, 13)."""
import pandas as pd
from sklearn.model_selection import train_test_split

# reuse make_model, CAPTURES and the column lists from grid.py without rerunning the grid
exec(open("grid.py").read().split("# split every capture")[0])

all_numbers = list(numbers)
no_counts = [c for c in all_numbers if not c.endswith("_per_min")]


def sample(df):
    return pd.concat([g.sample(min(len(g), 5000), random_state=42)
                      for _, g in df.groupby("is_botnet")])


# baseline: the original model, logistic regression trained on Virut only
virut = pd.read_csv("scenario5_clean.csv")
virut = train_test_split(virut, test_size=0.25, stratify=virut["is_botnet"],
                         random_state=42)[0]
numbers = all_numbers  # make_model reads this list
baseline = make_model("logistic").fit(virut[numbers + words], virut["is_botnet"])

# chosen on development data: forest without counts, trained on all seven families
train = pd.concat([sample(pd.read_csv(f"{name}_clean.csv"))
                   for name in CAPTURES.values()])
numbers = no_counts
chosen = make_model("forest").fit(train[numbers + words], train["is_botnet"])

rows = []
for family, name in [("Neris", "scenario1"), ("Rbot", "scenario3"),
                     ("Rbot", "scenario4"), ("Virut", "scenario13")]:
    test = pd.read_csv(f"{name}_clean.csv")
    for label, model, cols in [("original", baseline, all_numbers),
                               ("combined", chosen, no_counts)]:
        pred = model.predict(test[cols + words])
        rows.append({
            "capture": f"{name} ({family})", "model": label,
            "recall": pred[test["is_botnet"] == 1].mean(),
            "fpr": pred[test["is_botnet"] == 0].mean(),
        })

results = pd.DataFrame(rows)
results.to_csv("final_results.csv", index=False)
print(results.round(3).to_string(index=False))