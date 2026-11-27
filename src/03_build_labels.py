"""
Step 3. Merge the two runs and label every question.
need_large = 1 only when the large model is right AND the small model is wrong.
(If both are right, or both are wrong, sending it to the large model gains nothing.)
The columns small_joules / large_joules hold the energy basis chosen in config.py
(ENERGY_BASIS = "net" or "gross"). Both versions are kept in the file.
Output: results/<RUN_TAG>/labels.csv
"""
import pandas as pd

from config import ENERGY_BASIS, OUT

q = pd.read_csv(OUT / "questions.csv", dtype={"gold": str})
if "subject" not in q.columns:
    q["subject"] = q["dataset"]
q = q[["qid", "dataset", "subject", "qtext"]]

keep = ["correct", "joules", "joules_net", "seconds", "out_tokens"]
raw = {side: pd.read_csv(OUT / f"runs_{side}.csv") for side in ("small", "large")}

# The idle power measured at the start of each session can differ by several watts
# (a T4 reported about 25 W in one session and about 31 W in another). To keep the
# idle-subtracted ("net") energy consistent, use ONE idle baseline for every row of
# both models: the median of all measured values.
if all("idle_w" in r.columns for r in raw.values()):
    all_idle = pd.concat([r["idle_w"] for r in raw.values()])
    IDLE_W = float(all_idle.median())
    print(f"Idle power values seen: min {all_idle.min():.1f} W, max {all_idle.max():.1f} W. "
          f"Using one baseline of {IDLE_W:.1f} W for net energy.\n")
else:
    IDLE_W = None

parts = {}
for side, r in raw.items():
    r = r.copy()
    if IDLE_W is not None and IDLE_W > 0:
        r["joules_net"] = (r["joules"] - IDLE_W * r["seconds"]).clip(lower=0.0)
    elif "joules_net" not in r.columns:        # older files without idle subtraction
        r["joules_net"] = r["joules"]
    r = r[["qid"] + keep].rename(columns={c: f"{side}_{c}" for c in keep})
    parts[side] = r

df = q.merge(parts["small"], on="qid").merge(parts["large"], on="qid")
for side in ("small", "large"):
    df[f"{side}_joules_gross"] = df[f"{side}_joules"]
    if ENERGY_BASIS == "net":
        df[f"{side}_joules"] = df[f"{side}_joules_net"]
df["need_large"] = ((df["large_correct"] == 1) & (df["small_correct"] == 0)).astype(int)
df.to_csv(OUT / "labels.csv", index=False)

print(f"{len(df)} questions with results from both models   (energy basis: {ENERGY_BASIS})\n")
print("Accuracy by dataset:")
print(df.groupby("dataset")[["small_correct", "large_correct"]].mean().round(3), "\n")
print(f"Mean energy per question (joules, GPU only, {ENERGY_BASIS}):")
print(df.groupby("dataset")[["small_joules", "large_joules"]].mean().round(2), "\n")
print("Who got it right?")
both = ((df.small_correct == 1) & (df.large_correct == 1)).sum()
only_s = ((df.small_correct == 1) & (df.large_correct == 0)).sum()
only_l = df["need_large"].sum()
neither = ((df.small_correct == 0) & (df.large_correct == 0)).sum()
print(f"  both right: {both}\n  only small right: {only_s}\n"
      f"  only large right (these need the large model): {only_l}\n  neither: {neither}")
