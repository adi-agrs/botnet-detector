"""Change one thing at a time in Rbot flows and see what affects detection."""
import pandas as pd
from sklearn.model_selection import train_test_split

# make_model is defined in grid.py; copy just that part so the grid doesn't rerun
source = open("grid.py").read()
exec(source.split("# split every capture")[0])


def split(name):
    df = pd.read_csv(f"{name}_clean.csv")
    return train_test_split(df, test_size=0.25, stratify=df["is_botnet"],
                            random_state=42)


rbot = split("scenario10")[1]
rbot = rbot[rbot["is_botnet"] == 1][numbers + words]

changes = {
    "nothing changed": [],
    "destinations": ["dests_per_min"],
    "ports": ["ports_per_min"],
    "destinations + ports": ["dests_per_min", "ports_per_min"],
    "flow rate": ["flows_per_min"],
    "protocol/state/dir": ["Proto", "State", "Dir"],
    "protocol only": ["Proto"],
    "state only": ["State"],
    "direction only": ["Dir"],
    "all per-minute": ["flows_per_min", "dests_per_min", "ports_per_min"],
}

for kind, family, name in [("logistic", "Virut", "scenario5"),
                           ("forest", "NSIS.ay", "scenario12")]:
    train = split(name)[0]
    model = make_model(kind).fit(train[numbers + words], train["is_botnet"])
    bots = train[train["is_botnet"] == 1]
    print(f"\n{kind} trained on {family}: share of Rbot flows caught")
    for label, cols in changes.items():
        altered = rbot.copy()
        for col in cols:
            # swap in the typical value from the training family's botnet flows
            typical = bots[col].median() if col in numbers else bots[col].mode()[0]
            altered[col] = typical
        print(f"  {label:22} {model.predict(altered).mean():.1%}")


train = split("scenario5")[0]
model = make_model("logistic").fit(train[numbers + words], train["is_botnet"])
prep, clf = model[0], model[-1]

def average(flows):
    t = prep.transform(flows[numbers + words])
    t = t.toarray() if hasattr(t, "toarray") else t
    return t.mean(axis=0)

gap = average(rbot) - average(train[train["is_botnet"] == 1])
onehot = prep.named_transformers_["onehotencoder"]
names = numbers + list(onehot.get_feature_names_out(words))
effect = pd.Series(gap * clf.coef_[0], index=names)
print("\nWhat lowers (-) or raises (+) Rbot's score compared with Virut")
print(effect.sort_values().round(2))

normal = split("scenario10")[1]
normal = normal[normal["is_botnet"] == 0][numbers + words].copy()
print("\nNormal flows flagged before:", f"{model.predict(normal).mean():.1%}")
for col in ["flows_per_min", "dests_per_min", "ports_per_min"]:
    normal[col] = train[train["is_botnet"] == 1][col].median()
print("Normal flows flagged after:", f"{model.predict(normal).mean():.1%}")