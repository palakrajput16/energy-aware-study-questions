# Energy-aware model choice for study questions: a pilot

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/palakrajput16/energy-aware-study-questions/blob/main/notebooks/run_pilot_colab.ipynb)

**Status: pilot study, exploratory.** Two open language models, one GPU, 300 public benchmark questions. The abstract was accepted for the STAR Global Conference 2026 (check the conference site for current details).

## In one paragraph

When students use a language model for study questions, where does the energy go, and could a university spend less of it without losing much accuracy? This repository measures GPU energy per answer for a small model (Qwen2.5-1.5B-Instruct) and a larger one (Qwen2.5-7B-Instruct, 4-bit) on 300 public questions, and tests a simple text-based router against random routing and simple rules. **It does not claim a new routing method.** Measured-energy routing already exists (see Related work). The contribution is an education-oriented measurement, a deliberately simple baseline, and a fully reproducible pipeline that a student can run on a free GPU.

## What the pilot found

| Finding | Evidence |
|---|---|
| The larger model is clearly more accurate on maths and science, but not distinguishable on the college subset | GSM8K 90% vs 68%, ARC 93% vs 73%, MMLU subset 63% vs 60% (intervals in the table below) |
| Almost all energy goes to long step-by-step answers | GSM8K is one third of the questions but 95.7% of the large model's energy |
| Energy follows how many tokens the model writes | On GSM8K, about 2.65 J per token (small) and 4.72 J per token (large); straight-line fit R squared 0.978 and 0.996 |
| A simple text-based router was not distinguishable from random routing | tf-idf logistic regression, AUC 0.58; +1.1 accuracy points over random at the same share (95% interval -0.8 to +3.1) |
| An **exploratory** task-aware policy cut energy substantially | Short-answer questions to the large model, long reasoning to the small model: 33.6% less energy than always-large (95% interval 30.6 to 36.4), 7.3 points lower accuracy, 7.7 points above always-small. **Found after looking at the data. Needs held-out validation** |

![Accuracy versus energy](results/pilot/figures/fig1_tradeoff.png)

### Headline numbers

Energy is gross GPU energy per question on a Tesla T4, one question at a time. Intervals are 95% bootstrap intervals.

| Policy | Accuracy | Energy per question | Sent to large model |
|---|---|---|---|
| Always small | 67.0% (61.7 to 72.3) | 212.6 J | 0% |
| Always large | 82.0% (77.7 to 86.0) | 333.9 J | 100% |
| Short answers to large, long reasoning to small (exploratory) | 74.7% (69.7 to 79.3) | 221.7 J | 66.7% |
| Long reasoning to large, short answers to small | 74.3% (69.3 to 79.3) | 324.8 J | 33.3% |
| Trained router (tf-idf logistic regression, threshold chosen to stay within 2 points of always-large) | 80.0% (75.3 to 84.3) | 317.8 J (includes 0.11 J router cost) | 79.3% |
| Oracle router (knows the answers, an upper bound) | 87.3% | 241.1 J | n/a |

Per dataset (accuracy with 95% Wilson intervals, gross energy per question):

| Dataset | Small model | Large model | Energy small / large |
|---|---|---|---|
| GSM8K (maths, step by step) | 68% (58 to 76) | 90% (83 to 94) | 621.6 J / 958.2 J |
| ARC-Challenge (science) | 73% (64 to 81) | 93% (86 to 97) | 8.2 J / 21.4 J |
| MMLU, 5 college subjects | 60% (50 to 69) | 63% (53 to 72) | 8.0 J / 22.1 J |

**Sensitivity to the energy definition.** With idle GPU power subtracted ("net", one baseline of 29.0 W), the router saving is 5.6% (2.7 to 9.2) and the exploratory rule saves 39.9% (37.0 to 42.6). Conclusions are the same. Gross is the headline number because the idle power read 25 to 32 W across sessions, which makes net energy fragile for the sub-second multiple-choice calls.

Everything in this section is produced by `src/05_evaluate_routing.py` and `src/08_extra_stats.py` (see `results/pilot/summary.json` and `results/pilot/extra_stats.txt`).

## What this does and does not show

| Supported by the pilot | Not supported |
|---|---|
| The larger model is more accurate on GSM8K and ARC | That routing "works": the text router was not distinguishable from random |
| Energy is dominated by long reasoning answers and tracks output length | That the short-answer rule is validated: it was chosen after seeing the data |
| Measured GPU energy per question for two open models on one GPU | Any statement about ChatGPT, Gemini or other commercial services |
| A campus scenario can be built from these measurements (relative savings only) | That absolute campus energy or CO2 figures are measurements |
| | That results hold for real student questions (these are benchmark questions) |

## Related work (read these first)

Measured-energy routing is not new. This project builds on and does not replace:

- **GreenServ** (Ziller et al., arXiv 2601.17551, 2026): context-aware routing among 16 open models using measured GPU energy. It also reports that task type is the most informative routing signal, which is consistent with the rule result here.
- **Measured Joules, Learned Routes** (Siddiqui et al., arXiv 2609.23085, 2026): learned routing on logged per-query GPU energy, idle-subtracted, using the same model family and benchmarks. A preprint.
- **Dauner and Socher** (Frontiers in Communication, 2025): energy and emissions across 14 open models, showing that reasoning-style outputs drive energy.
- **Garg et al.** (arXiv 2601.08844) and **Sundaram et al.** (ICAIR 2025): small versus large model comparisons, where large-model energy was estimated, not measured.

What this repository adds is narrower: an education question mix, a transparent baseline compared with simple rules, subject-level reporting, and a measured-to-scenario step. Please verify citation details against the originals before reusing them.

## Method

1. **Questions** (`01_prepare_data.py`): 300 questions sampled with seed 42 from GSM8K (100), ARC-Challenge (100) and five MMLU college subjects (100).
2. **Runs** (`02_run_models.py`): each model answers every question one at a time with greedy decoding. GPU energy is read from the NVIDIA NVML cumulative energy counter before and after each call. Gross and idle-subtracted energy are both stored. GSM8K answers are capped at 320 new tokens, multiple-choice at 8.
3. **Labels** (`03_build_labels.py`): a question "needs the large model" only if the large model was right and the small one wrong.
4. **Router** (`04_train_router.py`): logistic regression on tf-idf text features plus simple length features, with 5-fold out-of-fold predictions. MiniLM embeddings are available with `ROUTER_FEATURES=minilm` (the reported numbers use tf-idf).
5. **Evaluation** (`05_evaluate_routing.py`): always-small, always-large, random routing at the same share, two one-line rules, the router, and an oracle, with a threshold sweep and bootstrap intervals.
6. **Campus scenario** (`06_campus_simulation.py`): scales measured per-question energy by assumed students, usage, data-centre overhead (PUE) and grid carbon intensity. **All of those are placeholders to verify.** Use the relative savings, not the absolute kWh or CO2.
7. **Figures and statistics** (`07_make_figures.py`, `08_extra_stats.py`).

**Measurement boundary.** GPU energy only (no CPU, RAM, networking or cooling), a single Tesla T4, one request at a time, the large model compressed to 4-bit and the small model not. Data-centre serving batches requests, so absolute joules will not transfer. Relative comparisons transfer better.

## Reproduce

**Re-analyse the published run logs (no GPU needed).** The repository ships per-question run logs without question text. Step 1 recreates the same 300 questions from the dataset sources using the fixed seed.

```bash
pip install -r requirements.txt
python src/01_prepare_data.py
python src/03_build_labels.py
python src/04_train_router.py
python src/05_evaluate_routing.py
python src/06_campus_simulation.py
python src/07_make_figures.py
python src/08_extra_stats.py
```

Check that step 3 prints "300 questions" and three datasets. If it prints fewer, the regenerated questions differ from those in the logs (for example because a dataset version changed), and the numbers will not match.

**Re-run the models.** Open `notebooks/run_pilot_colab.ipynb` in Colab on a T4 GPU. The large model download is about 15 GB.

**Environment variables:** `SMOKE=1` (tiny test), `RUN_TAG=pilot|full`, `N_PER=<questions per dataset>`, `ROUTER_FEATURES=tfidf|minilm`, `ENERGY_BASIS=gross|net`.

## Repository layout

```text
src/            pipeline steps 01 to 08, config.py, utils.py
tests/          make_fake_runs.py (dry run with invented data, refuses to run outside RUN_TAG=test)
notebooks/      run_pilot_colab.ipynb
results/pilot/  run logs (no question text), per-question metrics, summary.json,
                pareto.csv, rules.csv, by_subject.csv, campus_*.csv, extra_stats.txt, figures/
```

## Limitations

1. Two models, one GPU, one request at a time. Related work uses pools of 9 to 16 models.
2. GPU energy only. Idle power varied by session, so net energy is less stable than gross.
3. GSM8K answers were capped at 320 tokens. 12 of 100 small-model and 5 of 100 large-model answers hit the cap and count as wrong. On answers that finished, accuracy was 73% (small) and 95% (large).
4. The large model rarely wrote the requested "####" marker (27% of replies, small model 1%), so GSM8K scoring mostly takes the last number in the reply.
5. Benchmark questions, not real student questions. The benchmarks may overlap with the models' training data.
6. MMLU subjects have only 20 questions each, so subject-level results are too thin to interpret.
7. The router threshold was chosen on the same data it is evaluated on, so its saving is optimistic.
8. The short-answer rule was found after seeing the data.
9. English questions only. Campus figures are scenarios resting on assumptions.

## Roadmap

- Validate the short-answer rule on fresh held-out questions.
- Raise the GSM8K token cap (for example 512) and add more questions per dataset.
- Add a second energy tool as a cross-check, more model pairs, and a k-nearest-neighbour router baseline.
- Replace the placeholder grid and PUE assumptions with sourced values.

## Data and model licenses

Datasets (GSM8K, ARC, MMLU) and models (Qwen2.5, MiniLM) have their own licenses. Check each dataset card and model card on Hugging Face before reuse. This repository does not redistribute question text or model weights. The code is released under the MIT License.

## Author

Palak Rajput. Questions and corrections are welcome through GitHub issues.
