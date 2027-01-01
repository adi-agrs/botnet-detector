import pandas as pd

import sys
name = sys.argv[1]

df = pd.read_csv(f"{name}.binetflow")

df["minute"] = pd.to_datetime(df["StartTime"]).dt.floor("1min")
groups = df.groupby(["SrcAddr", "minute"])

df["flows_per_min"] = groups["DstAddr"].transform("size")
df["dests_per_min"] = groups["DstAddr"].transform("nunique")
df["ports_per_min"] = groups["Dport"].transform("nunique")


 # only keep trusted labels

is_botnet = df["Label"].str.contains("Botnet")
is_normal = df["Label"].str.contains("Normal")
df = df[is_normal | is_botnet].copy()

# is_botnet = 1, is_normal = 0
df["is_botnet"] = df["Label"].str.contains("Botnet").astype(int)

print(df.isna().sum())
print(df["is_botnet"].value_counts())

df.to_csv(f"{name}_clean.csv", index=False)