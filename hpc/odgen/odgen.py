#!/usr/bin/env python
"""OpenDialKG response generation for the BLEU / Distinct-n comparison (cluster script).

For one backbone and one architecture (memory or rag) it takes the TOP-1 item of the per-candidate reranker run of that architecture on the 500 fresh OpenDialKG
instances (file odgen_top1.json, built from the saved reranker outputs) and asks the same backbone to write ONE short sentence that continues the conversation and
mentions that item. This mirrors the ReDial response generation (Section 4.3): the prompt is the same for both architectures, so the architectures differ only in the
item that is verbalised. The reference is the dataset's own assistant response (field gold_response).
Decoding as in the ReDial notebooks: greedy, repetition_penalty 1.3, no_repeat_ngram_size 4, at most 50 new tokens, text cut at a paragraph break or markdown bold.
Resumable: one record is appended per instance; instances already in the output file are skipped.

Dry run (no GPU):  python odgen.py --data-dir D --out-dir O --condition gemma_memory --dry-run
"""
import argparse, os, sys, json, re, time
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--condition", required=True, choices=["qwen_memory", "qwen_rag", "gemma_memory", "gemma_rag"])
ap.add_argument("--n-run", type=int, default=0); ap.add_argument("--dry-run", action="store_true")
ARGS = ap.parse_args()
MODEL_ID = {"qwen": "Qwen/Qwen2.5-7B-Instruct", "gemma": "google/gemma-2-9b-it"}[ARGS.condition.split("_")[0]]
paths = {}
for dp, _, fns in os.walk(ARGS.data_dir):
    for f in fns:
        if f in ("opendialkg_test_fresh_500.jsonl", "odgen_top1.json"): paths[f] = os.path.join(dp, f)
for f in ("opendialkg_test_fresh_500.jsonl", "odgen_top1.json"): assert f in paths, f"{f} not found under {ARGS.data_dir}"
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
inst = load(paths["opendialkg_test_fresh_500.jsonl"]); top1 = json.load(open(paths["odgen_top1.json"]))[ARGS.condition]
RUN = [x for x in inst if x["instance_id"] in top1 and x.get("gold_response")]
if ARGS.n_run: RUN = RUN[:ARGS.n_run]
print(f"{ARGS.condition}: {len(RUN)} instances with a top-1 item and a reference (of {len(inst)})")

def recent_turns(history, n=6):
    parts = re.split(r'(?=(?:INITIATOR/SEEKER|RESPONDENT/RECOMMENDER):)', history)
    return [p.strip() for p in parts if p.strip()][-n:]
def build_prompt(history, name):
    context = "\n".join(recent_turns(history))
    return f"""You are a conversational assistant that talks about movies, books, people and related topics.

Conversation so far:
{context}

Your reply should be about "{name}".

Write exactly ONE short sentence (no more than 25 words) that replies to the user, naturally continuing the conversation and mentioning "{name}". Output ONLY that one sentence — no headings, no lists, no extra commentary, no second sentence, and nothing about any other topic.

Reply sentence:"""
if ARGS.dry_run:
    x = RUN[0]; print(build_prompt(x["dialogue_history"], top1[x["instance_id"]])); print("reference:", x["gold_response"]); print("DRY RUN OK"); sys.exit(0)

import torch, transformers
assert torch.cuda.is_available(), "No GPU visible: run inside a GPU job"
assert transformers.__version__ == "4.46.3", "Install transformers==4.46.3 (the version all earlier runs used)"
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16), device_map="cuda:0")
model.eval(); print("Loaded", MODEL_ID, "on", torch.cuda.get_device_name(0), flush=True)
def generate(prompt, max_new_tokens=50):
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.3, no_repeat_ngram_size=4, pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    if '\n\n' in text or '**' in text: text = text.split('\n\n')[0].split('**')[0].strip()
    return text
os.makedirs(ARGS.out_dir, exist_ok=True)
out_path = f"{ARGS.out_dir}/odgen_{ARGS.condition}.jsonl"
done = {json.loads(l)["instance_id"] for l in open(out_path, encoding="utf-8") if l.strip()} if os.path.exists(out_path) else set()
print(f"{out_path}: {len(done)} already done of {len(RUN)}", flush=True)
t0 = time.time(); n_new = 0
for x in RUN:
    iid = x["instance_id"]
    if iid in done: continue
    name = top1[iid]; s = time.time()
    gen = generate(build_prompt(x["dialogue_history"], name))
    with open(out_path, "a", encoding="utf-8") as fo:
        fo.write(json.dumps({"instance_id": iid, "condition": ARGS.condition, "model": MODEL_ID, "item": name, "generated": gen, "reference": x["gold_response"], "latency_s": time.time() - s}) + "\n"); fo.flush(); os.fsync(fo.fileno())
    done.add(iid); n_new += 1
    if n_new % 25 == 0 or n_new <= 2: print(f"[{len(done)}/{len(RUN)}] {name!r} -> {gen!r} | elapsed {(time.time()-t0)/60:.1f} min", flush=True)
print("Finished.")
