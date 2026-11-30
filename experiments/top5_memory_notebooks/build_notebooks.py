#!/usr/bin/env python3
"""
Builds four ready-to-upload Kaggle notebooks (.ipynb) for the full
500-instance Memory-reranker evaluation runs:
  - Mistral_Full_Run.ipynb
  - Qwen_Full_Run.ipynb
  - Gemma_Full_Run.ipynb
  - Zephyr_Full_Run.ipynb

Every code cell is preceded by a markdown cell naming what it does, so the
notebook is self-explanatory inside Kaggle's interface.
"""
import json
import os

OUT_DIR = "notebooks"   # folder that receives the four generated notebooks
os.makedirs(OUT_DIR, exist_ok=True)


def md(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
                "mimetype": "text/x-python",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "pygments_lexer": "ipython3",
                "nbconvert_exporter": "python",
                "file_extension": ".py",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ---------------------------------------------------------------------------
# Shared cell content
# ---------------------------------------------------------------------------

SETUP_0_FILES = '''# SETUP-0-FILES
import os
targets = {'final_sample_500.jsonl', 'kbrd_predictions_turnlevel_filtered.jsonl',
           'movies_with_mentions.csv'}
paths = {}
for dirpath, dirnames, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        if f in targets:
            paths[f] = os.path.join(dirpath, f)
missing = targets - paths.keys()
if missing:
    print(f"Missing — need to upload: {missing}")
else:
    print("All files found:", paths)
OUT = '/kaggle/working'
'''


def setup_1_install(model_id):
    return f'''# SETUP-1-INSTALL
MODEL_ID = "{model_id}"
import torch
assert torch.cuda.is_available(), "No GPU — check Settings > Accelerator"
!pip uninstall -y transformers huggingface_hub
!pip install -q "transformers==4.46.3" "bitsandbytes>=0.46.1" accelerate sentencepiece
'''


SETUP_2_VERIFY = '''# SETUP-2-VERIFY
import transformers, huggingface_hub
print("transformers:", transformers.__version__)
print("huggingface_hub:", huggingface_hub.__version__)
'''

RESTART_NOTE = '''## ⚠️ STOP — full session restart required here

Click the **power icon** (top of the Kaggle notebook editor) and choose
**"Restart & Clear Cell Outputs"** — a plain re-run of the cells is **not**
enough, because Python caches the old `transformers`/`huggingface_hub`
modules in memory from before the install.

After the restart, run **SETUP-2-VERIFY** below and confirm it prints
`transformers: 4.46.3` before continuing to the next cell. If it still
shows an old version number, the restart did not actually happen — repeat
it.
'''

AUTH_HF = '''# AUTH-HF
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login

user_secrets = UserSecretsClient()
hf_token = user_secrets.get_secret("HF_TOKEN")
login(token=hf_token)
print("Authenticated with Hugging Face")
'''

LOAD_MODEL = '''# LOAD-MODEL
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="cuda:0")
print(f"Loaded {MODEL_ID}")
'''

DATA_CONTEXT = '''# DATA-CONTEXT
import json, re, csv

def load(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f]

sample_500 = load(paths['final_sample_500.jsonl'])
kbrd_pool = {r["instance_id"]: r["ranked_items"] for r in load(paths['kbrd_predictions_turnlevel_filtered.jsonl'])}

MOVIE_LOOKUP = {}
with open(paths['movies_with_mentions.csv'], encoding='utf-8') as f:
    for row in csv.DictReader(f):
        MOVIE_LOOKUP[row["movieId"]] = row["movieName"]

def build_memory_from_history(history):
    parts = re.split(r'(?=(?:INITIATOR/SEEKER|RESPONDENT/RECOMMENDER):)', history)
    out = []
    for p in parts:
        p = p.strip()
        if p.startswith("INITIATOR/SEEKER:"):
            t = p[len("INITIATOR/SEEKER:"):].strip()
            if t:
                out.append(t)
    return out[-10:]

def extract_numbers(raw):
    m = re.search(r'\\[[\\d,\\s"\\']+\\]', raw)
    if not m:
        return None
    try:
        nums = json.loads(m.group(0))
        nums = [int(n) for n in nums]
        return nums if len(nums) == 5 else None
    except (json.JSONDecodeError, ValueError):
        return None

print(f"Loaded {len(sample_500)} evaluation instances")
'''

PROMPT_GEN_MISTRAL_QWEN = '''# PROMPT-GEN
def rerank_prompt(preferences, candidate_titles):
    pref_str = "; ".join(preferences) if preferences else "no clear preferences stated"
    cand_str = "\\n".join(f"{i+1}. {t}" for i, t in enumerate(candidate_titles))
    return f"""The user's preferences, extracted from the conversation: {pref_str}

Note: any @NUMBER (e.g. @161831) is an internal placeholder for a movie already mentioned — not a username or handle.

Example 1 — clear preferences, reorder candidates to put the best fit first:
Preferences: I love Denzel Washington movies
Candidates: 1. Coco 2. The Equalizer 3. Up 4. Training Day 5. Frozen
Answer: [2, 4, 1, 3, 5]

Example 2 — vague or no clear preferences, still produce your own genuine ranking, never decline, never simply repeat the candidate order:
Preferences: no clear preferences stated
Candidates: 1. Coco 2. Frozen 3. Up 4. Moana 5. Inside Out
Answer: [3, 1, 5, 2, 4]

Now do the same for this case.
Candidates, already ranked by a recommender system (best guesses first):
{cand_str}

Respond with ONLY a JSON list of EXACTLY 5 candidate numbers — no explanation, no titles, no extra text, even if preferences are unclear.
Answer:"""

def generate(prompt, max_new_tokens=60):
    inputs = tokenizer.apply_chat_template([{"role":"user","content":prompt}],
             add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
'''

PROMPT_GEN_GEMMA_ZEPHYR = '''# PROMPT-GEN
def rerank_prompt(preferences, candidate_titles):
    pref_str = "; ".join(preferences) if preferences else "no clear preferences stated"
    cand_str = "\\n".join(f"{i+1}. {t}" for i, t in enumerate(candidate_titles))
    return f"""The user's preferences, extracted from the conversation: {pref_str}

Note: any @NUMBER (e.g. @161831) is an internal placeholder for a movie already mentioned — not a username or handle.

Example 1 — clear preferences, reorder candidates to put the best fit first:
Preferences: I love Denzel Washington movies
Candidates: 1. Coco 2. The Equalizer 3. Up 4. Training Day 5. Frozen
Answer: [4, 2, 1, 5, 3]

Example 2 — vague or no clear preferences, still produce your own genuine ranking based on the ACTUAL candidates below, never decline, never reuse a previous example's answer:
Preferences: no clear preferences stated
Candidates: 1. Moana 2. The Dark Knight 3. Shrek 4. Finding Nemo 5. Inception
Answer: [5, 2, 4, 1, 3]

Now do the same for this case, using ONLY the candidates listed below — do not reuse numbers or orderings from the examples above.
Candidates, already ranked by a recommender system (best guesses first):
{cand_str}

Respond with ONLY a JSON list of EXACTLY 5 candidate numbers — no explanation, no titles, no extra text, even if preferences are unclear.
Answer:"""

def generate(prompt, max_new_tokens=60):
    inputs = tokenizer.apply_chat_template([{"role":"user","content":prompt}],
             add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
'''

RUN_FULL = '''# RUN-FULL
import time

out_path = f'{OUT}/memory_predictions_final500_{MODEL_ID.split("/")[-1]}.jsonl'
done = {json.loads(l)["instance_id"] for l in open(out_path, encoding='utf-8')} if os.path.exists(out_path) else set()
print(f"{len(done)} already done")

with open(out_path, 'a', encoding='utf-8') as out:
    for n, inst in enumerate(sample_500):
        iid = inst["instance_id"]
        if iid in done:
            continue
        pool = kbrd_pool.get(iid, [])
        if not pool:
            continue
        titles = [MOVIE_LOOKUP.get(m, m) for m in pool]
        prefs = build_memory_from_history(inst["dialogue_history"])

        start = time.time()
        raw = generate(rerank_prompt(prefs, titles))
        latency_ms = (time.time() - start) * 1000

        nums = extract_numbers(raw)
        if nums:
            valid_nums = [i for i in nums if 1 <= i <= len(pool)]
            n_violations = len(nums) - len(valid_nums)
            parsed_ids = [pool[i-1] for i in valid_nums]
        else:
            parsed_ids = []
            n_violations = None

        out.write(json.dumps({
            "instance_id": iid,
            "ranked_items": parsed_ids,
            "n_violations": n_violations,
            "latency_ms": latency_ms,
            "raw": raw
        }) + '\\n')
        out.flush()
        if (n+1) % 50 == 0:
            print(f"[{n+1}/{len(sample_500)}]")

print(f"Done — {MODEL_ID}")
'''

CHECK_FULL = '''# CHECK-FULL
results = load(out_path)
valid = [r for r in results if r["ranked_items"]]
mean_latency = sum(r["latency_ms"] for r in results) / len(results)
total_violations = sum(r["n_violations"] for r in results if r["n_violations"] is not None)

print(f"{MODEL_ID}")
print(f"Valid: {len(valid)}/{len(results)} ({len(valid)/len(results):.1%})")
print(f"Mean latency: {mean_latency:.0f}ms")
print(f"Total invalid-index count: {total_violations}")
'''


def build(model_id, model_name, gated, prompt_block):
    cells = []
    cells.append(md(f"# {model_name} — Full 500-Instance Memory Reranker Evaluation\n\n"
                     f"This notebook runs the full evaluation of **{model_name}** as the Memory "
                     f"reranker in the CRS pipeline, over the full 500-instance matched sample. "
                     f"It has already passed the 100-instance screening stage (valid-parse rate, "
                     f"KBRD-identity-match rate, and few-shot example-copying rate all checked and "
                     f"acceptable) and is cleared for this full run.\n\n"
                     f"**Run the cells in order, top to bottom.** A session restart is required "
                     f"partway through — the markdown cell before SETUP-2-VERIFY tells you when."))

    cells.append(md("## Cell: SETUP-0-FILES — locate the required input files\n\n"
                     "Searches `/kaggle/input` for the three files this notebook needs: "
                     "`final_sample_500.jsonl` (the 500-instance evaluation sample), "
                     "`kbrd_predictions_turnlevel_filtered.jsonl` (KBRD's candidate pools), and "
                     "`movies_with_mentions.csv` (movie ID → title lookup). If any are missing, "
                     "add the corresponding Kaggle dataset under \"Add Input\" before continuing."))
    cells.append(code(SETUP_0_FILES))

    cells.append(md("## Cell: SETUP-1-INSTALL — set the model ID and install the pinned library versions\n\n"
                     f"Sets `MODEL_ID = \"{model_id}\"` and installs the exact library versions "
                     "validated for this project (`transformers==4.46.3`), after explicitly "
                     "uninstalling the Kaggle-image defaults first. This avoids the version-conflict "
                     "errors (`FLASH_ATTN_KERNEL_VERSIONS` / `download_url` ImportErrors) seen with "
                     "newer `transformers` releases."))
    cells.append(code(setup_1_install(model_id)))

    cells.append(md(RESTART_NOTE))

    cells.append(md("## Cell: SETUP-2-VERIFY — confirm the installed versions after restart\n\n"
                     "Run this only **after** a full session restart (power icon). It must print "
                     "`transformers: 4.46.3` — if it shows an older/different version, the restart "
                     "did not take effect; restart again before proceeding."))
    cells.append(code(SETUP_2_VERIFY))

    if gated:
        cells.append(md("## Cell: AUTH-HF — authenticate with Hugging Face (gated model)\n\n"
                         f"{model_name} is a gated model — this cell logs in using an `HF_TOKEN` "
                         "Kaggle secret (Add-ons → Secrets) so the model weights can be downloaded. "
                         "You must have already requested and been granted access to this model on "
                         "its Hugging Face model page."))
        cells.append(code(AUTH_HF))

    cells.append(md("## Cell: LOAD-MODEL — load the tokenizer and 4-bit quantized model onto the GPU\n\n"
                     f"Downloads and loads {model_name} in 4-bit precision (via `bitsandbytes`) onto "
                     "the GPU. This is the slowest one-off step — expect a few minutes depending on "
                     "model size and download speed."))
    cells.append(code(LOAD_MODEL))

    cells.append(md("## Cell: DATA-CONTEXT — load the evaluation data and define helper functions\n\n"
                     "Loads the 500-instance sample, KBRD's candidate pools, and the movie-title "
                     "lookup. Defines `build_memory_from_history()` (extracts the user's stated "
                     "preferences from the dialogue) and `extract_numbers()` (the validated, "
                     "quote-tolerant JSON-list parser for the model's raw output)."))
    cells.append(code(DATA_CONTEXT))

    cells.append(md("## Cell: PROMPT-GEN — define the reranking prompt and the generate() function\n\n"
                     f"The validated prompt template for {model_name}, including the two worked "
                     "few-shot examples (with genuinely different, non-trivial answers to avoid the "
                     "example-copying failure mode seen in earlier screening), plus `generate()`, "
                     "which applies the model's chat template and runs greedy decoding."))
    cells.append(code(prompt_block))

    cells.append(md("## Cell: RUN-FULL — run the full 500-instance evaluation\n\n"
                     "Iterates over all 500 evaluation instances, generating a reranking for each one "
                     "and recording: the parsed ranked items, `n_violations` (count of any out-of-range "
                     "indices returned), `latency_ms` (per-instance generation time), and the raw model "
                     "output. Results are appended to a `.jsonl` file in `/kaggle/working` and the cell "
                     "is resumable — if interrupted, re-running it will skip instances already done. "
                     "This is the longest-running cell (likely 30–90+ minutes depending on the model)."))
    cells.append(code(RUN_FULL))

    cells.append(md("## Cell: CHECK-FULL — summarize the full-run results\n\n"
                     "Prints the overall valid-output rate, mean per-instance latency, and total "
                     "invalid-index (violation) count across all 500 instances — the headline numbers "
                     "to bring back for the cross-model comparison table."))
    cells.append(code(CHECK_FULL))

    cells.append(md(f"---\n### Output file\n\nResults are saved to:\n`/kaggle/working/memory_predictions_final500_{model_id.split('/')[-1]}.jsonl`\n\n"
                     "Download this file from the Kaggle notebook's Output tab once the run completes."))

    return make_notebook(cells)


notebooks = {
    "Mistral_Full_Run.ipynb": build(
        "mistralai/Mistral-7B-Instruct-v0.2", "Mistral-7B-Instruct-v0.2",
        gated=False, prompt_block=PROMPT_GEN_MISTRAL_QWEN),
    "Qwen_Full_Run.ipynb": build(
        "Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct",
        gated=False, prompt_block=PROMPT_GEN_MISTRAL_QWEN),
    "Gemma_Full_Run.ipynb": build(
        "google/gemma-2-9b-it", "Gemma-2-9B-it",
        gated=True, prompt_block=PROMPT_GEN_GEMMA_ZEPHYR),
    "Zephyr_Full_Run.ipynb": build(
        "HuggingFaceH4/zephyr-7b-beta", "Zephyr-7B-beta",
        gated=False, prompt_block=PROMPT_GEN_GEMMA_ZEPHYR),
}

for fname, nb in notebooks.items():
    out_path = os.path.join(OUT_DIR, fname)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Wrote {out_path}")
