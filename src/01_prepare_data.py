"""
Step 1. Download the three public datasets and build one table of questions.
Output: results/<RUN_TAG>/questions.csv
"""
import math
import random

import pandas as pd
from datasets import load_dataset

from config import MMLU_SUBJECTS, N_PER_DATASET, OUT, SEED

random.seed(SEED)
LETTERS = "ABCDEFGH"
rows = []


def mcq_prompt(question, options):
    lines = [f"{LETTERS[i]}. {o}" for i, o in enumerate(options)]
    return (f"Question: {question}\n" + "\n".join(lines) +
            "\nAnswer with only the letter of the correct option.")


# ---- GSM8K (grade-school maths word problems, needs step-by-step reasoning) --
ds = load_dataset("openai/gsm8k", "main", split="test")
for i in random.sample(range(len(ds)), N_PER_DATASET["gsm8k"]):
    ex = ds[i]
    gold = ex["answer"].split("####")[-1].strip().replace(",", "")
    prompt = ("Solve the problem step by step. End your reply with the final "
              "numeric answer on its own line in the form '#### <number>'.\n\n"
              f"Problem: {ex['question']}")
    rows.append(dict(qid=f"gsm8k-{i}", dataset="gsm8k", subject="grade-school maths",
                     qtext=ex["question"], prompt=prompt, gold=gold))

# ---- ARC-Challenge (grade-school science, multiple choice) -------------------
ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
for i in random.sample(range(len(ds)), N_PER_DATASET["arc"]):
    ex = ds[i]
    labels, texts = ex["choices"]["label"], ex["choices"]["text"]
    if ex["answerKey"] not in labels:
        continue
    gold = LETTERS[labels.index(ex["answerKey"])]
    rows.append(dict(qid=f"arc-{i}", dataset="arc", subject="grade-school science",
                     qtext=ex["question"],
                     prompt=mcq_prompt(ex["question"], texts), gold=gold))

# ---- MMLU subset (college-level knowledge, multiple choice) ------------------
per_subject = math.ceil(N_PER_DATASET["mmlu"] / len(MMLU_SUBJECTS))
mmlu_rows = []
for subject in MMLU_SUBJECTS:
    ds = load_dataset("cais/mmlu", subject, split="test")
    k = min(per_subject, len(ds))
    for i in random.sample(range(len(ds)), k):
        ex = ds[i]
        gold = LETTERS[ex["answer"]]
        mmlu_rows.append(dict(qid=f"mmlu-{subject}-{i}", dataset="mmlu",
                              subject=subject, qtext=ex["question"],
                              prompt=mcq_prompt(ex["question"], ex["choices"]),
                              gold=gold))
random.shuffle(mmlu_rows)
rows += mmlu_rows[:N_PER_DATASET["mmlu"]]

df = pd.DataFrame(rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
df.to_csv(OUT / "questions.csv", index=False)
print(df["dataset"].value_counts())
print(f"Saved {len(df)} questions to {OUT / 'questions.csv'}")
