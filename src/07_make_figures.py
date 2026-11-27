"""
Step 7. Make the figures for the abstract, poster and paper.
Outputs in results/<RUN_TAG>/figures/:
  fig1_tradeoff.png            accuracy vs energy, with baselines and simple rules
  fig2_energy_by_dataset.png   energy per question by dataset and model
  fig3_campus.png              campus scenario (assumption-driven)
  fig4_routing_by_subject.png  which subjects get sent to the large model
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import ENERGY_BASIS, FIGS, OUT

pareto = pd.read_csv(OUT / "pareto.csv")
rules = pd.read_csv(OUT / "rules.csv")
labels = pd.read_csv(OUT / "labels.csv")
summary = json.loads((OUT / "summary.json").read_text())
scen = pd.read_csv(OUT / "campus_scenarios.csv")
bysub = pd.read_csv(OUT / "by_subject.csv")

xlabel = f"Energy per question (joules, GPU only, {ENERGY_BASIS})"

# ---- Figure 1: accuracy vs energy -------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot(pareto["energy_j"], 100 * pareto["accuracy"], lw=2, label="Router (threshold sweep)")
ax.plot(pareto["rand_energy_j"], 100 * pareto["rand_accuracy"], "--", lw=1.5,
        label="Random routing, same share")
length = rules[rules["rule"] == "length"].sort_values("energy_j")
ax.plot(length["energy_j"], 100 * length["accuracy"], ":", lw=1.8,
        label="Rule: route long questions to large")
for key, name, marker in [("always_small", "Always small", "s"),
                          ("always_large", "Always large", "D"),
                          ("oracle", "Oracle router", "^")]:
    ax.scatter(summary[key]["energy_j"], 100 * summary[key]["accuracy"], s=70,
               marker=marker, zorder=3, label=name)
tr = summary["task_type_rule"]
ax.scatter(tr["energy_j"], 100 * tr["accuracy"], s=90, marker="P", zorder=3,
           label="Rule: reasoning tasks to large")
sr = summary["short_answer_to_large_rule"]
ax.scatter(sr["energy_j"], 100 * sr["accuracy"], s=90, marker="X", zorder=3,
           label="Rule: short answers to large (exploratory)")
r = summary["routed"]
ax.scatter(r["energy_j"], 100 * r["accuracy"], s=180, marker="*", zorder=4,
           label="Chosen router operating point")
ax.set_xlabel(xlabel)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Accuracy versus energy: routing study questions")
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIGS / "fig1_tradeoff.png", dpi=200)
plt.close(fig)

# ---- Figure 2: energy by dataset (log scale) --------------------------------
g = labels.groupby("dataset")[["small_joules", "large_joules"]].mean()
ax = g.plot(kind="bar", figsize=(6.5, 4), logy=True, rot=0)
ax.set_ylabel("Mean energy per question (joules, log scale)")
ax.set_xlabel("")
ax.set_title("Reasoning questions cost far more than recall questions")
ax.legend(["Small model", "Large model"])
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(FIGS / "fig2_energy_by_dataset.png", dpi=200)
plt.close()

# ---- Figure 3: campus scenario (balanced mix, medium usage) -----------------
v = scen[(scen["mix"] == "balanced") & (scen["usage"] == "medium")]
p = v.pivot(index="students", columns="strategy", values="kwh_per_year") / 1000.0
ax = p[["always_large", "routed"]].plot(kind="bar", figsize=(6.5, 4), rot=0)
ax.set_ylabel("Scenario energy (MWh per year)")
ax.set_xlabel("Number of students")
ax.set_title("Campus scenario (assumption-driven, not a measurement)")
ax.legend(["Always large", "Routed"])
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(FIGS / "fig3_campus.png", dpi=200)
plt.close()

# ---- Figure 4: which subjects need the large model --------------------------
b = bysub.sort_values("share_sent_to_large")
fig, ax = plt.subplots(figsize=(7, 0.45 * len(b) + 1.6))
ax.barh(b["subject"], 100 * b["share_sent_to_large"])
ax.set_xlabel("Share of questions the router sends to the large model (%)")
ax.set_title("Which subjects need the large model?")
ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(FIGS / "fig4_routing_by_subject.png", dpi=200)
plt.close(fig)
print("Saved figures to", FIGS)
