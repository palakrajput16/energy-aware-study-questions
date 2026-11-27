"""
Step 4. Train the router (a small classifier that predicts "does this question
need the large model?") and get honest out-of-fold predictions for every question.
Every question is scored by a model that never saw that question in training.
Outputs: results/<RUN_TAG>/oof_scores.csv, router.joblib, router_meta.json
"""
import json
import re
import time

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (ASSUMED_ROUTER_POWER_W, N_FOLDS, OUT, ROUTER_C,
                    ROUTER_FEATURES, SEED)

df = pd.read_csv(OUT / "labels.csv")
y = df["need_large"].values

NUM_COLS = ["n_words", "n_chars", "n_numbers", "n_sentences", "avg_word_len"]


def numeric_features(texts):
    rows = []
    for t in texts:
        words = t.split()
        rows.append(dict(
            n_words=len(words),
            n_chars=len(t),
            n_numbers=len(re.findall(r"\d+(?:\.\d+)?", t)),
            n_sentences=max(1, len(re.findall(r"[.!?]", t))),
            avg_word_len=(sum(len(w) for w in words) / len(words)) if words else 0.0))
    return pd.DataFrame(rows, columns=NUM_COLS)


_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _embedder


def featurize(texts):
    texts = list(texts)
    nums = numeric_features(texts)
    if ROUTER_FEATURES == "minilm":
        emb = get_embedder().encode(texts, batch_size=64, show_progress_bar=False,
                                    normalize_embeddings=True)
        emb_df = pd.DataFrame(emb, columns=[f"emb{i}" for i in range(emb.shape[1])])
        return pd.concat([emb_df, nums], axis=1)
    out = nums.copy()
    out.insert(0, "qtext", texts)
    return out


def build_model(feature_df):
    if ROUTER_FEATURES == "minilm":
        emb_cols = [c for c in feature_df.columns if c not in NUM_COLS]
        pre = ColumnTransformer([("emb", "passthrough", emb_cols),
                                 ("num", StandardScaler(), NUM_COLS)])
    else:
        pre = ColumnTransformer([
            ("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000), "qtext"),
            ("num", StandardScaler(), NUM_COLS)])
    clf = LogisticRegression(C=ROUTER_C, max_iter=2000, class_weight="balanced")
    return Pipeline([("pre", pre), ("clf", clf)])


X = featurize(df["qtext"])
n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
print(f"Questions: {len(y)}   need_large=1: {n_pos}   need_large=0: {n_neg}")
k = min(N_FOLDS, n_pos, n_neg)
if k < 2:
    raise SystemExit("Too few examples of one class to train a router. "
                     "Use more questions (raise N_PER) before continuing.")

skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
scores = cross_val_predict(build_model(X), X, y, cv=skf, method="predict_proba")[:, 1]
auc = roc_auc_score(y, scores)
print(f"Out-of-fold ROC AUC: {auc:.3f}   (0.5 = no better than a coin flip)")

# Final router trained on everything, for later use
final = build_model(X).fit(X, y)
joblib.dump(final, OUT / "router.joblib")

# Router cost: time to score ONE question end to end, times an assumed power
sample = list(df["qtext"].head(20))
featurize(sample[:1])                       # warm-up (loads the embedder)
t0 = time.perf_counter()
for text in sample:
    final.predict_proba(featurize([text]))
latency = (time.perf_counter() - t0) / len(sample)
overhead_j = latency * ASSUMED_ROUTER_POWER_W
print(f"Router latency per question: {latency * 1000:.1f} ms  "
      f"(~{overhead_j:.3f} J at {ASSUMED_ROUTER_POWER_W} W assumed)")

out = df.copy()
out["score_need_large"] = scores
out.to_csv(OUT / "oof_scores.csv", index=False)
(OUT / "router_meta.json").write_text(json.dumps(dict(
    features=ROUTER_FEATURES, n_folds=k, oof_auc=auc,
    router_latency_s=latency, router_overhead_j=overhead_j,
    assumed_router_power_w=ASSUMED_ROUTER_POWER_W), indent=2))
