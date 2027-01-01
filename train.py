import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

df = pd.read_csv("scenario5_clean.csv")

numbers = ["Dur", "TotPkts", "TotBytes", "SrcBytes",
           "flows_per_min", "dests_per_min", "ports_per_min"]
words = ["Proto", "State", "Dir"]

X = df[numbers + words]
y = df["is_botnet"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# must come BEFORE prep, because prep uses it
log_and_scale = make_pipeline(FunctionTransformer(np.log1p), StandardScaler())

prep = make_column_transformer(
    (log_and_scale, numbers),
    (OneHotEncoder(handle_unknown="ignore"), words),
)
model = make_pipeline(
    prep, LogisticRegression(max_iter=1000, class_weight="balanced")
)

model.fit(X_train, y_train)
pred = model.predict(X_val)

print(confusion_matrix(y_val, pred))
print(classification_report(y_val, pred))


prob = model.predict_proba(X_val)[:, 1]   # probability of botnet

for cutoff in [0.5, 0.7, 0.9]:
    print("\nCutoff:", cutoff)
    print(confusion_matrix(y_val, prob >= cutoff))

forest = make_pipeline(
    make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), words),
        remainder="passthrough",
    ),
    RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
    ),
)

forest.fit(X_train, y_train)
forest_prob = forest.predict_proba(X_val)[:, 1]

print("\nRANDOM FOREST")
print(classification_report(y_val, forest_prob >= 0.5))

for cutoff in [0.5, 0.7, 0.9]:
    print("\nCutoff:", cutoff)
    print(confusion_matrix(y_val, forest_prob >= cutoff))