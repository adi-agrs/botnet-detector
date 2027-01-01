"""Step 4: which machines raise an alert, and how quickly?"""
import pandas as pd

# reuse the two trained models from final.py without rerunning the final test
exec(open("final.py").read().split("rows = []")[0])

MIN_FLOWS, MIN_SHARE = 10, 0.5  # fixed before looking at any results

rows = []
for name in ["scenario1", "scenario3", "scenario4", "scenario13"]:
    test = pd.read_csv(f"{name}_clean.csv", parse_dates=["minute"])
    infected = set(test.loc[test["is_botnet"] == 1, "SrcAddr"])
    clean = set(test["SrcAddr"]) - infected

    for label, model, cols in [("original", baseline, all_numbers),
                               ("combined", chosen, no_counts)]:
        test["flagged"] = model.predict(test[cols + words])
        windows = test.groupby(["SrcAddr", "minute"])["flagged"].agg(["size", "mean"])
        alerts = windows[(windows["size"] >= MIN_FLOWS) & (windows["mean"] > MIN_SHARE)]
        first_alert = alerts.reset_index().groupby("SrcAddr")["minute"].min()

        delays = []
        for ip in infected & set(first_alert.index):
            start = test.loc[(test["SrcAddr"] == ip) & (test["is_botnet"] == 1), "minute"].min()
            delays.append((first_alert[ip] - start).total_seconds() / 60)

        rows.append({
            "capture": name, "model": label,
            "infected_caught": f"{len(delays)}/{len(infected)}",
            "clean_flagged": f"{len(clean & set(first_alert.index))}/{len(clean)}",
            "median_delay_min": pd.Series(delays, dtype=float).median(),
        })

results = pd.DataFrame(rows)
results.to_csv("alert_results.csv", index=False)
print(results.to_string(index=False))