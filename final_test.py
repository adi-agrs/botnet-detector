import pandas as pd
from train import model, forest, numbers, words

for name in ["scenario9", "scenario10"]:
    df = pd.read_csv(f"{name}_clean.csv")
    normal = df[df["is_botnet"] == 0]
    bots = df[df["is_botnet"] == 1]

    for label, m in [("logistic", model), ("forest", forest)]:
        print(f"\n{name} {label}")
        false_alarms = m.predict(normal[numbers + words]).mean()
        print(f"false positive rate: {false_alarms:.3f}")

        for ip, flows in bots.groupby("SrcAddr"):
            caught = m.predict(flows[numbers + words]).mean()
            print(f"  {ip}: recall {caught:.3f} ({len(flows)} flows)")