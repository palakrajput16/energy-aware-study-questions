"""
Step 6. Scale the per-question results up to a campus, under stated assumptions.
All campus numbers are SCENARIOS built from measured per-question energy plus the
assumptions in config.py (students, usage, PUE, grid intensity). They are not
measurements of any real campus.
Outputs: results/<RUN_TAG>/campus_by_mix.csv, campus_scenarios.csv
"""
import json

import numpy as np
import pandas as pd

from config import (ACADEMIC_DAYS_PER_YEAR, GRID_KG_CO2_PER_KWH, MIXES, OUT, PUE,
                    QUERIES_PER_STUDENT_PER_DAY, STUDENT_COUNTS)

df = pd.read_csv(OUT / "oof_scores.csv")
meta = json.loads((OUT / "router_meta.json").read_text())
summary = json.loads((OUT / "summary.json").read_text())
t_star = summary["chosen_threshold"]

df["route_large"] = df["score_need_large"] >= t_star
df["routed_joules"] = np.where(df["route_large"], df["large_joules"],
                               df["small_joules"]) + meta["router_overhead_j"]
df["routed_correct"] = np.where(df["route_large"], df["large_correct"], df["small_correct"])

per = df.groupby("dataset").agg(
    always_small_j=("small_joules", "mean"), always_large_j=("large_joules", "mean"),
    routed_j=("routed_joules", "mean"), always_small_acc=("small_correct", "mean"),
    always_large_acc=("large_correct", "mean"), routed_acc=("routed_correct", "mean"))
print("Per-dataset means:\n", per.round(3), "\n")

# ---------------- workload mixes: weight datasets by campus usage -------------
mix_rows = []
for mix_name, weights in MIXES.items():
    w = pd.Series(weights).reindex(per.index).fillna(0.0)
    w = w / w.sum()
    row = dict(mix=mix_name)
    for col in per.columns:
        row[col] = float((per[col] * w).sum())
    row["saving_vs_large_pct"] = 100 * (1 - row["routed_j"] / row["always_large_j"])
    row["acc_delta_pp_vs_large"] = 100 * (row["routed_acc"] - row["always_large_acc"])
    mix_rows.append(row)
by_mix = pd.DataFrame(mix_rows)
by_mix.to_csv(OUT / "campus_by_mix.csv", index=False)
print("Relative saving by workload mix (this does not depend on campus size):")
print(by_mix[["mix", "saving_vs_large_pct", "acc_delta_pp_vs_large"]].round(1), "\n")

# ---------------- absolute scenarios (assumption-driven) ----------------------
rows = []
for _, m in by_mix.iterrows():
    for strategy, col in [("always_large", "always_large_j"),
                          ("routed", "routed_j"),
                          ("always_small", "always_small_j")]:
        for n_students in STUDENT_COUNTS:
            for level, q in QUERIES_PER_STUDENT_PER_DAY.items():
                queries = n_students * q * ACADEMIC_DAYS_PER_YEAR
                kwh = queries * m[col] / 3.6e6 * PUE
                rows.append(dict(mix=m["mix"], strategy=strategy, students=n_students,
                                 usage=level, queries_per_year=queries,
                                 kwh_per_year=kwh,
                                 kg_co2_per_year=kwh * GRID_KG_CO2_PER_KWH))
sc = pd.DataFrame(rows)
sc.to_csv(OUT / "campus_scenarios.csv", index=False)

view = sc[(sc["mix"] == "balanced") & (sc["usage"] == "medium")]
pivot = view.pivot(index="students", columns="strategy", values="kwh_per_year")
pivot["saved_kwh"] = pivot["always_large"] - pivot["routed"]
print(f"Balanced mix, medium usage ({QUERIES_PER_STUDENT_PER_DAY['medium']} questions per "
      f"student per day, {ACADEMIC_DAYS_PER_YEAR} days, PUE {PUE}):")
print(pivot.round(1))
print(f"\nGrid intensity used: {GRID_KG_CO2_PER_KWH} kg CO2/kWh (placeholder, verify).")
