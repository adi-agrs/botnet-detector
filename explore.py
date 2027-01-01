import pandas as pd

df = pd.read_csv("scenario5.binetflow")

print(df.shape) # rows, cols
print(df.head()) # 5 rows
print(df.dtypes) # type of each col

def simplify(label):
    if "Botnet" in label:
        return "botnet"
    if "Normal" in label:
        return "normal"
    return "background"

df["group"] = df["Label"].apply(simplify)
print(df["group"].value_counts())