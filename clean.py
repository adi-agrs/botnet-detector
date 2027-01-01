import pandas as pd

df = pd.read_csv("scenario5.binetflow")

# per-machine behavior (count before dropping background flows)
df["minute"] = pd.to_datetime(df["StartTime"]).dt.floor("1min")
groups = df.groupby(["SrcAddr", "minute"])

df["flows_per_min"] = groups["DstAddr"].transform("size")
df["dests_per_min"] = groups["DstAddr"].transform("nunique")
df["ports_per_min"] = groups["Dport"].transform("nunique")

# keep only flows with a label we can trust
is_botnet = df["Label"].str.contains("Botnet")
is_normal = df["Label"].str.contains("Normal")
df = df[is_botnet | is_normal].copy()

df["is_botnet"] = is_botnet[df.index].astype(int)

print(df[["flows_per_min", "dests_per_min", "ports_per_min"]].head())
df.to_csv("scenario5_clean.csv", index=False)