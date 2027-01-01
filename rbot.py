"""How does Rbot botnet traffic differ from other families and normal traffic?"""
import pandas as pd

files = {"Rbot": "scenario10", "NSIS.ay": "scenario12",
         "Virut": "scenario5", "Neris": "scenario9"}
numbers = ["Dur", "TotPkts", "TotBytes", "SrcBytes",
           "flows_per_min", "dests_per_min", "ports_per_min"]

groups = {}
for family, name in files.items():
    df = pd.read_csv(f"{name}_clean.csv")
    groups[family] = df[df["is_botnet"] == 1]
    if family == "Rbot":
        groups["normal"] = df[df["is_botnet"] == 0]

print("\nMEDIANS")
print(pd.DataFrame({g: d[numbers].median() for g, d in groups.items()}).round(2))

for col in ["Proto", "State", "Dir"]:
    print(f"\n{col} (share of flows)")
    for g, d in groups.items():
        top = d[col].value_counts(normalize=True, dropna=False).head(4)
        print(f"  {g:8}", {k: f"{v:.0%}" for k, v in top.items()})