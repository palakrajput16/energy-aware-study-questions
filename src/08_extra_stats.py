"""
Step 8. Extra statistics behind the findings: confidence intervals, significance checks,
where the energy goes, the effect of the GSM8K token cap, and joules per token.
Run after steps 3 to 5.
Output: results/<RUN_TAG>/extra_stats.txt  (also printed)
"""
import json
from math import sqrt

import numpy as np
import pandas as pd

from config import ENERGY_BASIS, OUT, SEED

rng = np.random.default_rng(SEED)
N_BOOT = 2000
lines = []


def say(text=""):
    print(text)
    lines.append(text)


df = pd.read_csv(OUT / "labels.csv")
oof = pd.read_csv(OUT / "oof_scores.csv")
summary = json.loads((OUT / "summary.json").read_text())
runs = {w: pd.read_csv(OUT / f"runs_{w}.csv") for w in ("small", "large")}

sc, lc = df["small_correct"].values, df["large_correct"].values
sj, lj = df["small_joules"].values, df["large_joules"].values
ds = df["dataset"].values
n = len(df)


def wilson(k, m, z=1.96):
    p = k / m
    d = 1 + z * z / m
    c = p + z * z / (2 * m)
    h = z * sqrt(p * (1 - p) / m + z * z / (4 * m * m))
    return (c - h) / d, (c + h) / d


say(f"Energy basis: {ENERGY_BASIS}   questions: {n}")
say("\n1) Accuracy with 95% Wilson intervals, and the paired difference (large minus small)")
for name in ["gsm8k", "arc", "mmlu"]:
    m = ds == name
    k = int(m.sum())
    a_s, a_l = wilson(sc[m].sum(), k), wilson(lc[m].sum(), k)
    idx = np.where(m)[0]
    diffs = [(lc[i] - sc[i]).mean() * 100 for i in (rng.choice(idx, k) for _ in range(N_BOOT))]
    b = int(((sc[m] == 1) & (lc[m] == 0)).sum())
    c = int(((sc[m] == 0) & (lc[m] == 1)).sum())
    chi = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    say(f"  {name:6s} small {sc[m].mean():.2f} [{a_s[0]:.2f},{a_s[1]:.2f}]  "
        f"large {lc[m].mean():.2f} [{a_l[0]:.2f},{a_l[1]:.2f}]  "
        f"diff {np.mean(diffs):+.1f} pp [{np.percentile(diffs, 2.5):+.1f},{np.percentile(diffs, 97.5):+.1f}]  "
        f"small-only right {b}, large-only right {c}, McNemar chi2 {chi:.1f}")

say("\n2) Share of the large model's energy by dataset")
tot = lj.sum()
say("  " + "   ".join(f"{d}: {lj[ds == d].sum() / tot * 100:.1f}%" for d in ["gsm8k", "arc", "mmlu"]))

say("\n3) Policies (accuracy %, energy J per question, 95% bootstrap intervals)")
is_g = ds == "gsm8k"
t = summary["chosen_threshold"]
policies = {
    "always small": np.zeros(n, bool),
    "always large": np.ones(n, bool),
    "short answers to large, long reasoning to small (EXPLORATORY)": ~is_g,
    "long reasoning to large, short answers to small": is_g,
    f"trained router (threshold {t:.2f})": oof["score_need_large"].values >= t,
}
for name, r in policies.items():
    a = np.where(r, lc, sc)
    e = np.where(r, lj, sj)
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        boots.append((a[i].mean() * 100, e[i].mean()))
    boots = np.array(boots)
    say(f"  {name:62s} acc {a.mean() * 100:5.1f} [{np.percentile(boots[:, 0], 2.5):.1f},{np.percentile(boots[:, 0], 97.5):.1f}]"
        f"   energy {e.mean():6.1f} [{np.percentile(boots[:, 1], 2.5):.1f},{np.percentile(boots[:, 1], 97.5):.1f}] J"
        f"   to large {r.mean() * 100:4.1f}%")

say("\n4) Router versus random routing at the same share (paired bootstrap, accuracy points)")
rl = oof["score_need_large"].values >= t
share = rl.mean()
diffs = []
for _ in range(N_BOOT):
    i = rng.integers(0, n, n)
    diffs.append((np.where(rl[i], lc[i], sc[i]).mean()
                  - (share * lc[i].mean() + (1 - share) * sc[i].mean())) * 100)
say(f"  router minus random: {np.mean(diffs):+.1f} pp  95% [{np.percentile(diffs, 2.5):+.1f}, {np.percentile(diffs, 97.5):+.1f}]")

say("\n5) Exploratory rule versus the two fixed baselines (paired bootstrap)")
r = ~is_g
res = {"saving vs always-large (%)": [], "accuracy vs always-small (pp)": [], "accuracy vs always-large (pp)": []}
for _ in range(N_BOOT):
    i = rng.integers(0, n, n)
    a_r, e_r = np.where(r[i], lc[i], sc[i]).mean(), np.where(r[i], lj[i], sj[i]).mean()
    res["saving vs always-large (%)"].append((1 - e_r / lj[i].mean()) * 100)
    res["accuracy vs always-small (pp)"].append((a_r - sc[i].mean()) * 100)
    res["accuracy vs always-large (pp)"].append((a_r - lc[i].mean()) * 100)
for k, v in res.items():
    say(f"  {k:32s} {np.mean(v):+.1f}  95% [{np.percentile(v, 2.5):+.1f}, {np.percentile(v, 97.5):+.1f}]")
say("  NOTE: this rule was suggested by looking at the pilot data. Treat it as exploratory.")

say("\n6) GSM8K token cap (320 tokens): truncated answers count as wrong")
for w, d in runs.items():
    g = d[d["dataset"] == "gsm8k"]
    cap = g["out_tokens"] >= 320
    say(f"  {w}: {int(cap.sum())} of {len(g)} hit the cap; accuracy {g['correct'].mean():.2f} overall, "
        f"{g[~cap]['correct'].mean():.2f} on answers that finished")

say("\n7) Energy per generated token on GSM8K (gross joules, straight-line fit)")
for w, d in runs.items():
    g = d[d["dataset"] == "gsm8k"]
    x, y = g["out_tokens"].values.astype(float), g["joules"].values
    slope, icpt = np.polyfit(x, y, 1)
    say(f"  {w}: {slope:.2f} J per token (intercept {icpt:.0f} J), R squared {np.corrcoef(x, y)[0, 1] ** 2:.3f}")

say("\n8) Idle power values recorded per row (watts). They vary by session, so net energy is less stable than gross.")
for w, d in runs.items():
    if "idle_w" in d.columns:
        say(f"  {w}: {d['idle_w'].round(1).value_counts().to_dict()}")

(OUT / "extra_stats.txt").write_text("\n".join(lines) + "\n")
