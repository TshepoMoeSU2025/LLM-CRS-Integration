#!/usr/bin/env python
"""CoRE-lite judging on the cluster (Section 3.7.2). One judge (Qwen2.5-7B-Instruct, 4-bit fp4), one prompt, one rubric for every reply.
The judge sees only the last turns of the conversation and ONE reply (no system label). It scores Coherence, Naturalness, Semantic Relevance and
Explainability from 0 to 4 and gives a short reason for each. Greedy decoding. Resumable: one record per item is appended; items already done are skipped.
Usage: python judge.py --data-dir . --out-dir OUT --shard K   (K in 0,1,2; items carry a shard number)   [--dry-run] [--n-run N]"""
import argparse, os, sys, json, re, time
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--shard", type=int, required=True); ap.add_argument("--n-run", type=int, default=0); ap.add_argument("--dry-run", action="store_true")
A = ap.parse_args()
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
path = None
for dp, _, fns in os.walk(A.data_dir):
    if "judge_items.jsonl" in fns: path = os.path.join(dp, "judge_items.jsonl")
assert path, "judge_items.jsonl not found"
ITEMS = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
RUN = [x for x in ITEMS if x["shard"] == A.shard]
if A.n_run: RUN = RUN[:A.n_run]
print(f"shard {A.shard}: {len(RUN)} items of {len(ITEMS)}")
RUBRIC = """You are an impartial evaluator of replies in conversations about movies, books, music and related topics. You will see the end of a conversation and one reply that is supposed to come next. Rate the reply on four factors, each from 0 to 4 (integers only).

Coherence: does the reply follow logically from the conversation and respond to what was just said?
  0 = contradicts or ignores the conversation; 2 = partly follows it; 4 = follows naturally and fits the conversation.
Naturalness: does the reply read like fluent, natural speech from a helpful person?
  0 = garbled or unnatural; 2 = understandable but stilted or awkward; 4 = fluent and natural.
Semantic Relevance: is the content of the reply relevant to what the user wants or is talking about (their request, interests or the topic)?
  0 = unrelated; 2 = loosely related; 4 = clearly relevant to the user's request or interests.
Explainability: does the reply give a reason or relevant information that helps the user understand why the item or answer is suitable?
  0 = no reason or information; 2 = a vague reason; 4 = a clear, specific reason tied to the conversation or the item.

Judge only the reply shown. Do not reward length. A short reply can score 4 on Coherence or Naturalness if it fits, but it cannot score high on Explainability without a reason."""
def build(x):
    return f"""{RUBRIC}

Conversation (most recent turns last):
{x['context']}

Reply to evaluate:
"{x['reply']}"

Give each score followed by a reason of at most 15 words, in exactly this format:
Coherence: <0-4> - <reason>
Naturalness: <0-4> - <reason>
Semantic Relevance: <0-4> - <reason>
Explainability: <0-4> - <reason>"""
PREFILL = "Coherence:"
FACTORS = ["Coherence", "Naturalness", "Semantic Relevance", "Explainability"]
def parse(text):
    out = {}
    for f in FACTORS:
        m = re.search(rf"{f}\s*:\s*([0-4])\b\s*[-–—:]?\s*(.*)", text)
        out[f] = (int(m.group(1)), m.group(2).strip()[:200]) if m else (None, "")
    return out
if A.dry_run:
    print(build(RUN[0]) + "\n" + PREFILL); print("DRY RUN OK"); sys.exit(0)
import torch, transformers
assert torch.cuda.is_available(), "No GPU visible: run inside a GPU job"
assert transformers.__version__ == "4.46.3", "Install transformers==4.46.3"
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16), device_map="cuda:0")
model.eval(); print("Loaded", MODEL_ID, "on", torch.cuda.get_device_name(0), flush=True)
def judge(x):
    text = tok.apply_chat_template([{"role": "user", "content": build(x)}], add_generation_prompt=True, tokenize=False) + PREFILL
    inp = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=170, do_sample=False, pad_token_id=tok.eos_token_id)
    return PREFILL + tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
os.makedirs(A.out_dir, exist_ok=True)
op = f"{A.out_dir}/judge_shard{A.shard}.jsonl"
done = {json.loads(l)["key"] for l in open(op, encoding="utf-8") if l.strip()} if os.path.exists(op) else set()
print(f"{op}: {len(done)} already done of {len(RUN)}", flush=True)
t0 = time.time(); n = 0
for x in RUN:
    if x["key"] in done: continue
    s = time.time(); raw = judge(x); sc = parse(raw)
    rec = {"key": x["key"], "domain": x["domain"], "instance_id": x["instance_id"], "condition": x["condition"], "raw": raw, "latency_s": time.time() - s}
    for f in FACTORS: rec[f] = sc[f][0]; rec[f + "_reason"] = sc[f][1]
    with open(op, "a", encoding="utf-8") as fo: fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush(); os.fsync(fo.fileno())
    done.add(x["key"]); n += 1
    if n <= 2 or n % 25 == 0: print(f"[{len(done)}/{len(RUN)}] {x['condition']} -> {[sc[f][0] for f in FACTORS]} | elapsed {(time.time()-t0)/60:.1f} min", flush=True)
print("Finished.")
