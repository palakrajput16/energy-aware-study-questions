"""
Central settings for the whole project. Every other script imports this file.
Change values here (or with environment variables), not inside the other scripts.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Run modes
#   SMOKE=1        tiny models + 5 questions per dataset, only to test the pipeline
#   RUN_TAG=pilot  results go to results/pilot/   (default)
#   RUN_TAG=full   results go to results/full/    (use with N_PER=400 or similar)
# ---------------------------------------------------------------------------
SMOKE = os.environ.get("SMOKE", "0") == "1"
RUN_TAG = "smoke" if SMOKE else os.environ.get("RUN_TAG", "pilot")

OUT = ROOT / "results" / RUN_TAG
FIGS = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

SEED = 42

# ---------------------------------------------------------------------------
# Models (check the license on each Hugging Face model card before you cite)
# ---------------------------------------------------------------------------
if SMOKE:
    SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    LARGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    LARGE_4BIT = False
    _default_n = 5
else:
    SMALL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    LARGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
    LARGE_4BIT = True          # 7B in fp16 does not fit on a 16 GB T4
    _default_n = 100

_n = int(os.environ.get("N_PER", _default_n))
N_PER_DATASET = {"gsm8k": _n, "arc": _n, "mmlu": _n}

MMLU_SUBJECTS = [
    "college_biology",
    "college_chemistry",
    "college_computer_science",
    "college_physics",
    "high_school_statistics",
]

# Maximum new tokens the model may generate per question
MAX_NEW_TOKENS = {"gsm8k": 320, "arc": 8, "mmlu": 8}

# ---------------------------------------------------------------------------
# Energy measurement
# ---------------------------------------------------------------------------
# Only used if the GPU energy counter (NVML) is unavailable. It is a crude fallback.
ASSUMED_GPU_POWER_W = 70.0
# Which GPU energy to use for results and routing decisions:
#   "gross" (default, used for the headline numbers) = everything the GPU drew during the call
#   "net"   = energy drawn during the call MINUS idle power x time
#             (the extra energy the answer caused; the approach used by recent
#              measured-energy routing papers)
# Both are always saved in the CSV files; this only selects the one used in steps 3 to 7.
ENERGY_BASIS = os.environ.get("ENERGY_BASIS", "gross")
# Power assumed for the router itself (feature extraction + classifier), in watts
ASSUMED_ROUTER_POWER_W = 30.0

# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
# "tfidf" is the default so the published numbers reproduce without downloading an
# embedding model. Set ROUTER_FEATURES=minilm to use MiniLM sentence embeddings instead.
ROUTER_FEATURES = os.environ.get("ROUTER_FEATURES", "tfidf")
ROUTER_C = 0.5
N_FOLDS = 5
# Choose the cheapest routing threshold whose accuracy is within this many
# percentage points of always-using-the-large-model.
TOLERANCE_PP = 2.0
N_BOOTSTRAP = 1000

# ---------------------------------------------------------------------------
# Campus scenario (ASSUMPTIONS, not measurements. Replace after you verify them)
# ---------------------------------------------------------------------------
STUDENT_COUNTS = [1000, 5000, 15000]
QUERIES_PER_STUDENT_PER_DAY = {"low": 3, "medium": 10, "high": 25}
ACADEMIC_DAYS_PER_YEAR = 180
# Data-centre overhead multiplier (PUE). 1.0 means "GPU only, as measured".
PUE = 1.2
# Grid carbon intensity in kg CO2 per kWh. PLACEHOLDER: look up the latest
# figure for India (for example in the CEA CO2 baseline database) and replace it.
GRID_KG_CO2_PER_KWH = 0.71
# Share of each question type in the campus workload
MIXES = {
    "reasoning_heavy": {"gsm8k": 0.60, "arc": 0.10, "mmlu": 0.30},
    "balanced":        {"gsm8k": 1 / 3, "arc": 1 / 3, "mmlu": 1 / 3},
    "recall_heavy":    {"gsm8k": 0.10, "arc": 0.45, "mmlu": 0.45},
}
