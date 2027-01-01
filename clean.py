import pandas as pd

df = pd.read_csv("scenario5.binetflow")


 # only keep trusted labels

is_botnet = df["Label"].str.contains("Botnet")
is_normal = df["Label"].str.contains("Normal")
df = df[is_normal | is_botnet].copy()

# is_botnet = 1, is_normal = 0
df["is_botnet"] = df["Label"].str.contains("Botnet").astype(int)

print(df.isna().sum())
print(df["is_botnet"].value_counts())

df.to_csv("scenario5_clean.csv", index=False)