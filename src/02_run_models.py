"""
Step 2. Run ONE model over all questions and record correctness, energy, time.
Usage:  python src/02_run_models.py --which small
        python src/02_run_models.py --which large
It can be stopped and restarted: finished questions are skipped.
Output: results/<RUN_TAG>/runs_<which>.csv  and  meta_<which>.json
"""
import argparse
import csv
import json

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import (ASSUMED_GPU_POWER_W, LARGE_4BIT, LARGE_MODEL, MAX_NEW_TOKENS,
                    OUT, SMALL_MODEL)
from utils import EnergyMeter, is_correct

parser = argparse.ArgumentParser()
parser.add_argument("--which", choices=["small", "large"], required=True)
args = parser.parse_args()

name = SMALL_MODEL if args.which == "small" else LARGE_MODEL
use_4bit = LARGE_4BIT and args.which == "large"
runs_path = OUT / f"runs_{args.which}.csv"

questions = pd.read_csv(OUT / "questions.csv", dtype={"gold": str})
done = set()
if runs_path.exists():
    prev = pd.read_csv(runs_path)
    fake = prev["energy_method"].astype(str).eq("fake")
    if "reply" in prev.columns:
        fake = fake | prev["reply"].astype(str).eq("fake")
    if fake.any():
        raise SystemExit(
            f"{runs_path.name} contains {int(fake.sum())} FAKE rows from the dry run. "
            "Remove them first (see GUIDE.md, Troubleshooting), then rerun.")
    done = set(prev["qid"])
todo = questions[~questions["qid"].isin(done)]
print(f"{name}: {len(done)} already done, {len(todo)} to go")
if len(todo) == 0:
    raise SystemExit("Nothing to do.")

# ------------------------------ load the model --------------------------------
tok = AutoTokenizer.from_pretrained(name)
kwargs = {"device_map": "auto"}
if use_4bit:
    kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16)
elif torch.cuda.is_available():
    kwargs["torch_dtype"] = torch.float16
model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
model.eval()

meter = EnergyMeter(ASSUMED_GPU_POWER_W)
print("Energy method:", meter.method)


def generate(prompt, max_new_tokens):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    meter.start()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.eos_token_id)
    joules, seconds = meter.stop()
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    reply = tok.decode(new_tokens, skip_special_tokens=True)
    return reply, joules, seconds, inputs["input_ids"].shape[1], len(new_tokens)


# Warm-up so the first measured question is not slower than the rest
for p in todo["prompt"].head(3):
    generate(p, 16)
idle_w = meter.idle_power_w(10)
print(f"Idle power: {idle_w:.1f} W "
      "(0.0 means no energy counter, so net energy equals gross energy)")

fields = ["qid", "dataset", "correct", "pred", "gold", "joules", "joules_net",
          "idle_w", "seconds", "in_tokens", "out_tokens", "energy_method", "reply"]
new_file = not runs_path.exists()
with open(runs_path, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    if new_file:
        writer.writeheader()
    for n, row in enumerate(todo.itertuples(index=False), 1):
        reply, joules, seconds, n_in, n_out = generate(
            row.prompt, MAX_NEW_TOKENS[row.dataset])
        ok, pred = is_correct(row.dataset, reply, row.gold)
        joules_net = max(joules - idle_w * seconds, 0.0)
        writer.writerow(dict(qid=row.qid, dataset=row.dataset, correct=ok,
                             pred=pred, gold=row.gold, joules=round(joules, 3),
                             joules_net=round(joules_net, 3),
                             idle_w=round(idle_w, 2),
                             seconds=round(seconds, 3), in_tokens=n_in,
                             out_tokens=n_out, energy_method=meter.method,
                             reply=reply[:500].replace("\n", " ")))
        f.flush()
        if n % 10 == 0:
            print(f"  {n}/{len(todo)} done")

meta = dict(model=name, which=args.which, quantized_4bit=use_4bit,
            energy_method=meter.method, idle_power_w=idle_w,
            torch=torch.__version__,
            gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"))
(OUT / f"meta_{args.which}.json").write_text(json.dumps(meta, indent=2))
print("Finished.", meta)
