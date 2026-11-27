"""
DRY RUN with fake data. Creates results/test/ so you can check that steps 3 to 7
work BEFORE spending GPU time. The numbers are invented: never use them in the paper.
Usage (from the project root):  RUN_TAG=test python tests/make_fake_runs.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import OUT, RUN_TAG  # noqa: E402

if RUN_TAG != "test":
    raise SystemExit(
        f"Refusing to write FAKE data into results/{RUN_TAG}/. "
        "Run it as:  RUN_TAG=test python tests/make_fake_runs.py")

rng = np.random.default_rng(0)
rows_q, rows_s, rows_l = [], [], []
subjects = ["college_biology", "college_chemistry", "college_computer_science",
            "college_physics", "high_school_statistics"]
words = ("energy model student question answer cell force probability variance "
         "reaction gene matrix algorithm sample mean rate total").split()

for ds in ["gsm8k", "arc", "mmlu"]:
    for i in range(100):
        d = rng.uniform()                                  # hidden difficulty
        n_words = int(15 + 50 * d + rng.integers(0, 10))
        text = " ".join(rng.choice(words, n_words))
        if ds == "gsm8k":
            text += " " + " ".join(str(int(x)) for x in rng.integers(2, 90, int(1 + 4 * d)))
        qid = f"{ds}-{i}"
        subject = ("grade-school maths" if ds == "gsm8k" else
                   "grade-school science" if ds == "arc" else subjects[i % 5])
        rows_q.append(dict(qid=qid, dataset=ds, subject=subject, qtext=text,
                           prompt=text, gold="A"))
        p_small = np.clip(0.85 - 0.8 * d, 0.02, 0.98)
        p_large = np.clip(0.97 - 0.45 * d, 0.02, 0.98)
        base_s, base_l = (90, 450) if ds == "gsm8k" else (4, 18)
        for rows, p, base in [(rows_s, p_small, base_s), (rows_l, p_large, base_l)]:
            gross = base * rng.lognormal(0, 0.25) * (0.7 + 0.6 * d)
            rows.append(dict(qid=qid, dataset=ds, correct=int(rng.uniform() < p),
                             pred="A", gold="A", joules=gross,
                             joules_net=max(gross - 0.2 * base * 0.1, 0.0), idle_w=15.0,
                             seconds=1.0, in_tokens=50, out_tokens=100,
                             energy_method="fake", reply="fake"))

pd.DataFrame(rows_q).to_csv(OUT / "questions.csv", index=False)
pd.DataFrame(rows_s).to_csv(OUT / "runs_small.csv", index=False)
pd.DataFrame(rows_l).to_csv(OUT / "runs_large.csv", index=False)
print("Fake data written to", OUT)
