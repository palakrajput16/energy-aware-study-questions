"""
Step 5. Compare always-small, always-large, random routing, two SIMPLE RULES
(by task type and by question length), your router, and a perfect "oracle" router.
Sweep the routing threshold to draw the trade-off curve, pick an operating point,
bootstrap a confidence interval, and break the results down by subject.

Why the simple rules matter: recent routing papers report that the TYPE of task is the
most informative signal. If a one-line rule does as well as your trained router, your
router adds little. Report that honestly.

Outputs: results/<RUN_TAG>/pareto.csv, rules.csv, by_subject.csv, summary.json
"""
import json

import numpy as np
import pandas as pd

from config import ENERGY_BASIS, N_BOOTSTRAP, OUT, SEED, TOLERANCE_PP

df = pd.read_csv(OUT / "oof_scores.csv")
if "subject" not in df.columns:
    df["subject"] = df["dataset"]
meta = json.loads((OUT / "router_meta.json").read_text())
overhead = meta["router_overhead_j"]

sc = df["small_correct"].values
lc = df["large_correct"].values
sj = df["small_joules"].values
lj = df["large_joules"].values
score = df["score_need_large"].values
need = df["need_large"].values

acc_s, acc_l = sc.mean(), lc.mean()
en_s, en_l = sj.mean(), lj.mean()


def evaluate(route_large, with_overhead=True):
    acc = np.where(route_large, lc, sc).mean()
    en = np.where(route_large, lj, sj).mean() + (overhead if with_overhead else 0.0)
    return acc, en


# ------------------------------- threshold sweep ------------------------------
rows = []
for t in np.concatenate([np.linspace(0, 1, 201), [1.01]]):
    rl = score >= t
    share = rl.mean()
    acc, en = evaluate(rl)
    rows.append(dict(
        threshold=t, share_large=share, accuracy=acc, energy_j=en,
        saving_vs_large_pct=100 * (1 - en / en_l),
        acc_delta_pp_vs_large=100 * (acc - acc_l),
        rand_accuracy=share * acc_l + (1 - share) * acc_s,   # random routing, same share
        rand_energy_j=share * en_l + (1 - share) * en_s))
pareto = pd.DataFrame(rows)
pareto.to_csv(OUT / "pareto.csv", index=False)

# ------------------------------- simple rule baselines ------------------------
rule_rows = []
is_reasoning = (df["dataset"] == "gsm8k").values          # step-by-step questions
a, e = evaluate(is_reasoning, with_overhead=False)
task_rule = dict(accuracy=float(a), energy_j=float(e), share_large=float(is_reasoning.mean()))
rule_rows.append(dict(rule="task_type (gsm8k to large, others to small)",
                      threshold=np.nan, share_large=is_reasoning.mean(), accuracy=a, energy_j=e))
# The reverse rule: long step-by-step questions to the SMALL model, short-answer questions
# to the LARGE model. Short answers cost only a few joules extra on the large model, so
# this spends accuracy where it is cheap. NOTE: it was suggested by looking at the pilot
# data, so treat it as exploratory and confirm it on held-out questions.
a, e = evaluate(~is_reasoning, with_overhead=False)
short_rule = dict(accuracy=float(a), energy_j=float(e), share_large=float((~is_reasoning).mean()))
rule_rows.append(dict(rule="short_answer_to_large (gsm8k to small, others to large)",
                      threshold=np.nan, share_large=(~is_reasoning).mean(), accuracy=a, energy_j=e))
_rng = np.random.default_rng(SEED + 1)
_sav, _dvs, _dvl = [], [], []
for _ in range(N_BOOTSTRAP):
    i = _rng.integers(0, len(df), len(df))
    r = ~is_reasoning[i]
    a_r = np.where(r, lc[i], sc[i]).mean(); e_r = np.where(r, lj[i], sj[i]).mean()
    _sav.append(100 * (1 - e_r / lj[i].mean()))
    _dvs.append(100 * (a_r - sc[i].mean())); _dvl.append(100 * (a_r - lc[i].mean()))
short_rule.update(saving_vs_large_pct=float(100 * (1 - e / en_l)),
                  saving_ci95_pct=[float(np.percentile(_sav, 2.5)), float(np.percentile(_sav, 97.5))],
                  accuracy_delta_pp_vs_small=float(100 * (a - acc_s)),
                  accuracy_delta_vs_small_ci95_pp=[float(np.percentile(_dvs, 2.5)), float(np.percentile(_dvs, 97.5))],
                  accuracy_delta_pp_vs_large=float(100 * (a - acc_l)),
                  accuracy_delta_vs_large_ci95_pp=[float(np.percentile(_dvl, 2.5)), float(np.percentile(_dvl, 97.5))],
                  extra_energy_vs_small_j=float(e - en_s))
n_words = df["qtext"].str.split().str.len().values
for q in list(np.linspace(0, 1, 101)):
    thr = np.quantile(n_words, q)
    rl = n_words >= thr
    a, e = evaluate(rl, with_overhead=False)
    rule_rows.append(dict(rule="length", threshold=thr, share_large=rl.mean(),
                          accuracy=a, energy_j=e))
a, e = evaluate(np.zeros(len(df), dtype=bool), with_overhead=False)
rule_rows.append(dict(rule="length", threshold=np.inf, share_large=0.0, accuracy=a, energy_j=e))
pd.DataFrame(rule_rows).to_csv(OUT / "rules.csv", index=False)

# ----------------------------- choose operating point -------------------------
ok = pareto[pareto["accuracy"] >= acc_l - TOLERANCE_PP / 100]
best = ok.sort_values(["energy_j", "accuracy"], ascending=[True, False]).iloc[0]
t_star = float(best["threshold"])
rl_star = score >= t_star

# --------------------------------- bootstrap ----------------------------------
rng = np.random.default_rng(SEED)
n = len(df)
savings, dacc = [], []
for _ in range(N_BOOTSTRAP):
    idx = rng.integers(0, n, n)
    a_r = np.where(rl_star[idx], lc[idx], sc[idx]).mean()
    e_r = np.where(rl_star[idx], lj[idx], sj[idx]).mean() + overhead
    savings.append(100 * (1 - e_r / lj[idx].mean()))
    dacc.append(100 * (a_r - lc[idx].mean()))
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

# --------------------------------- by subject ---------------------------------
tmp = df.copy()
tmp["route_large"] = rl_star
tmp["routed_correct"] = np.where(rl_star, lc, sc)
tmp["routed_j"] = np.where(rl_star, lj, sj) + overhead
bysub = tmp.groupby("subject").agg(
    n=("qid", "count"), small_acc=("small_correct", "mean"), large_acc=("large_correct", "mean"),
    routed_acc=("routed_correct", "mean"), share_sent_to_large=("route_large", "mean"),
    small_j=("small_joules", "mean"), large_j=("large_joules", "mean"),
    routed_j=("routed_j", "mean"))
bysub["saving_vs_large_pct"] = 100 * (1 - bysub["routed_j"] / bysub["large_j"])
bysub["accuracy_gap_small_vs_large_pp"] = 100 * (bysub["large_acc"] - bysub["small_acc"])
bysub = bysub.sort_values("share_sent_to_large", ascending=False)
bysub.to_csv(OUT / "by_subject.csv")

o_acc, o_en = evaluate(need == 1, with_overhead=False)
summary = dict(
    n_questions=int(n),
    energy_basis=ENERGY_BASIS,
    always_small=dict(accuracy=float(acc_s), energy_j=float(en_s)),
    always_large=dict(accuracy=float(acc_l), energy_j=float(en_l)),
    oracle=dict(accuracy=float(o_acc), energy_j=float(o_en)),
    task_type_rule=task_rule,
    short_answer_to_large_rule=short_rule,
    chosen_threshold=t_star,
    tolerance_pp=TOLERANCE_PP,
    routed=dict(accuracy=float(best["accuracy"]), energy_j=float(best["energy_j"]),
                share_sent_to_large=float(best["share_large"]),
                saving_vs_large_pct=float(best["saving_vs_large_pct"]),
                saving_ci95_pct=ci(savings),
                accuracy_delta_pp_vs_large=float(best["acc_delta_pp_vs_large"]),
                accuracy_delta_ci95_pp=ci(dacc)),
    note=("Threshold was chosen on the same data it is evaluated on, so the saving is "
          "optimistic. In the full study, choose the threshold on one split and report "
          "results on a separate held-out split."))
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))

print(f"Questions: {n}   energy basis: {ENERGY_BASIS}")
print(f"Always small : accuracy {acc_s:.3f}   energy {en_s:.2f} J/question")
print(f"Always large : accuracy {acc_l:.3f}   energy {en_l:.2f} J/question")
print(f"Task-type rule: accuracy {task_rule['accuracy']:.3f}   energy {task_rule['energy_j']:.2f} "
      f"J/question   (sends {100 * task_rule['share_large']:.0f}% to large)")
print(f"Short-answer-to-large rule (exploratory): accuracy {short_rule['accuracy']:.3f}   "
      f"energy {short_rule['energy_j']:.2f} J/question")
print(f"   saving vs always-large {short_rule['saving_vs_large_pct']:.1f}% "
      f"(95% CI {short_rule['saving_ci95_pct'][0]:.1f} to {short_rule['saving_ci95_pct'][1]:.1f}); "
      f"accuracy vs always-small {short_rule['accuracy_delta_pp_vs_small']:+.1f} pp, "
      f"vs always-large {short_rule['accuracy_delta_pp_vs_large']:+.1f} pp")
print(f"Oracle router: accuracy {o_acc:.3f}   energy {o_en:.2f} J/question")
print(f"\nRouter at threshold {t_star:.3f} (accuracy within {TOLERANCE_PP} pp of large):")
r = summary["routed"]
print(f"  accuracy {r['accuracy']:.3f}   energy {r['energy_j']:.2f} J/question")
print(f"  sends {100 * r['share_sent_to_large']:.1f}% of questions to the large model")
print(f"  energy saving vs always-large: {r['saving_vs_large_pct']:.1f}%  "
      f"(95% CI {r['saving_ci95_pct'][0]:.1f} to {r['saving_ci95_pct'][1]:.1f})")
print(f"  accuracy change vs always-large: {r['accuracy_delta_pp_vs_large']:+.1f} pp  "
      f"(95% CI {r['accuracy_delta_ci95_pp'][0]:+.1f} to {r['accuracy_delta_ci95_pp'][1]:+.1f})")
print("\nRandom routing sending the same share to the large model would give "
      f"accuracy {pareto.loc[pareto.threshold == t_star, 'rand_accuracy'].iloc[0]:.3f} "
      f"at {pareto.loc[pareto.threshold == t_star, 'rand_energy_j'].iloc[0]:.2f} J/question.")
print("\nBy subject (sorted by share sent to the large model):")
print(bysub[["n", "small_acc", "large_acc", "share_sent_to_large",
             "saving_vs_large_pct"]].round(2))
