#!/usr/bin/env python
"""ReDial per-candidate LLM scorer (Section 4.2.7, held-out confirmation set), as a plain script for the HPC cluster, for a NEW backbone.

Same scorer, prompt, shuffle seed, pool (KBRD's 50), chunking (10 candidates per prompt), prefill, 'null' ban, stop string and parsing as
RAG_scored_batched_v4_KAGGLE.ipynb with SAMPLE_SOURCE = "heldout", FACTS_MODE = "candidate_info", CAND_FACTS_K = 3, INPUT_MODE = "clean".
The held-out instance list is rebuilt exactly as in the notebook (frozen file minus the 500 sample and its conversations, target in the pool,
random.Random(42) shuffle) and checked against the Qwen2.5-7B file of that run.
The knowledge-graph facts (the dialogue facts and the facts about each candidate) are NOT retrieved again: they are copied from the Qwen run's
output file, so the only thing that differs between the two runs is the backbone (and the hardware / batch size).
Resumable: one record is appended per instance and instances already in the output file are skipped.

Dry run (no GPU, no model):  python rdrr_hpc.py --data-dir D --out-dir O --dry-run
Smoke test:                  python rdrr_hpc.py --data-dir D --out-dir O --model google/gemma-2-9b-it --n-run 2 --tag-suffix _smoke
Shard k of n:                --shard K/N  (every N-th instance of the held-out order, starting at K) and give each shard its own --tag-suffix
"""
import argparse, os, sys, glob, json, time, re, html, csv, random, hashlib
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--model", default="google/gemma-2-9b-it")
ap.add_argument("--model-path", default="", help="local folder with the weights (tokenizer and weights only); --model still names the output file")
ap.add_argument("--arm", default="facts", choices=["facts", "memory", "conv"], help="facts = graph facts for the dialogue and each candidate (copied from the Qwen held-out run); memory = the seeker's earlier lines, no facts; conv = the conversation only, no facts")
ap.add_argument("--shard", default="", help="K/N")
ap.add_argument("--n-run", type=int, default=0, help="score only the first N instances of this shard (0 = all)")
ap.add_argument("--tag-suffix", default="")
ap.add_argument("--batch-chunks", type=int, default=2, help="prompts per generate call (lowered automatically after an out-of-memory error)")
ap.add_argument("--dry-run", action="store_true", help="build the instance list and the first prompt, check them, and stop (no GPU)")
ARGS = ap.parse_args()

MODEL_ID = ARGS.model
MODEL_SLUG = MODEL_ID.split("/")[-1].lower().replace(".", "")
POOL_SIZE = 50; CHUNK_SIZE = 10; MAX_NEW_TOKENS = 1500; HELDOUT_SEED = 42; CAND_FACTS_K = 3
ARM = ARGS.arm
FACTS_MODE = "candidate_info"; INPUT_MODE = "clean"; SHUFFLE_CANDIDATES = True

# ---------------- files ----------------
want = {"frozen": "eval_instances_turnlevel_FROZEN_v1.jsonl", "pool": "kbrd_predictions_turnlevel_filtered.jsonl",
        "sample": "final_sample_500.jsonl", "movies": "movies_with_mentions.csv",
        "qwen": "rag_scored_batched_qwen25-7b-instruct_clean_pool50_reachable_candidate_info_heldout.jsonl"}
paths = {}
for dp, _, fns in os.walk(ARGS.data_dir):
    for f in fns:
        for k, n in want.items():
            if f == n: paths[k] = os.path.join(dp, f)
for k in want:
    assert k in paths, f"{want[k]} not found under {ARGS.data_dir}"
    print("OK     ", k, "->", paths[k])
OUT = ARGS.out_dir; os.makedirs(OUT, exist_ok=True)

def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

# ---------------- data (as in the notebook's DATA-CONTEXT) ----------------
sample_500 = load(paths["sample"])
kbrd_pool = {r["instance_id"]: [str(m) for m in r["ranked_items"]] for r in load(paths["pool"])}
MOVIE_LOOKUP = {}
with open(paths["movies"], encoding="utf-8") as f:
    for row in csv.DictReader(f):
        MOVIE_LOOKUP[row["movieId"]] = row["movieName"]
def reachable(s): return bool(set(map(str, s["ground_truth_items"])) & set(kbrd_pool[s["instance_id"]]))
frozen = load(paths["frozen"])
gt_key = next((k for k in ("ground_truth_items", "ground_truth", "target_items", "gt_items") if k in frozen[0]), None)
assert gt_key and "dialogue_history" in frozen[0], f"unexpected fields in the frozen file: {list(frozen[0])}"
conv_of = lambda iid: str(iid).rsplit("_t", 1)[0]
main_ids = {s["instance_id"] for s in sample_500}
main_convs = {conv_of(s["instance_id"]) for s in sample_500}
held = [{"instance_id": x["instance_id"], "dialogue_history": x["dialogue_history"], "ground_truth_items": [str(g) for g in x[gt_key]]}
        for x in frozen if x["instance_id"] not in main_ids and conv_of(x["instance_id"]) not in main_convs and x["instance_id"] in kbrd_pool]
pool_reach = [s for s in held if reachable(s)]
random.Random(HELDOUT_SEED).shuffle(pool_reach)
qrec = {r["instance_id"]: r for r in load(paths["qwen"])}
RUN_ALL = pool_reach[:len(qrec)]          # the Qwen run took the first 450 of the shuffled reachable instances (N_RUN = 450)
print(f"frozen {len(frozen)} -> held {len(held)} -> reachable {len(pool_reach)} -> first {len(RUN_ALL)} | Qwen file {len(qrec)} records")
assert {s["instance_id"] for s in RUN_ALL} == set(qrec), "held-out set differs from the Qwen run's instances: wrong frozen file or pool file"
same_order = [s["instance_id"] for s in RUN_ALL] == list(qrec)
print("same order as the Qwen file:", same_order)
assert same_order, "order differs from the Qwen file"
for s in RUN_ALL:                               # facts and pool must match what the Qwen run saw
    r = qrec[s["instance_id"]]
    assert set(r["candidate_facts"]) == set(kbrd_pool[s["instance_id"]]), f"candidate set differs for {s['instance_id']}"
    assert r["n_candidates"] == len(kbrd_pool[s["instance_id"]])
RUN = RUN_ALL
if ARGS.shard:
    k, n = map(int, ARGS.shard.split("/")); RUN = RUN[k::n]
if ARGS.n_run: RUN = RUN[:ARGS.n_run]
print(f"RUN = {len(RUN)} instances (shard {ARGS.shard or 'all'})")

def clean_history(h):
    h = html.unescape(h)
    return re.sub(r'@(\d+)', lambda m: '"%s"' % MOVIE_LOOKUP[m.group(1)] if m.group(1) in MOVIE_LOOKUP else "a movie", h)
def prep_history(h): return clean_history(h)

# ---------------- prompt (verbatim from the notebook) ----------------
PREFILL = '[\n  {\n    "index": 1,\n    "score":'
STOP_STRINGS = ["\n]"]
# ---- Memory arm: the seeker's own earlier lines, cleaned as in the ReDial Memory architecture (identifiers resolved to titles, HTML decoded, greetings / thanks / goodbyes and exact duplicates removed, last 10 lines) ----
BACKCHANNEL = re.compile(r"^(hi( there)?|hello( there)?|greetings?|hey|thanks?( you)?( so much| a lot)?|thank you( for (the )?(help|helping me|suggestions?))?|ok(ay)?|good ?bye|bye|have a (good|great|nice) (day|one|night)|you too|sounds good|will do|lol|haha|how are you\??|i'?m good!?|good)\W*$", re.I)
def memory_lines(history):
    parts = re.split(r'(?=(?:INITIATOR/SEEKER|RESPONDENT/RECOMMENDER):)', history)
    seen, out = set(), []
    for p in parts:
        p = p.strip()
        if not p.startswith("INITIATOR/SEEKER:"): continue
        t = clean_history(p[len("INITIATOR/SEEKER:"):]).strip()
        k = t.lower()
        if not t or BACKCHANNEL.match(k) or k in seen: continue
        seen.add(k); out.append(t)
    return out[-10:]

def build_scoring_prompt(dialogue_history, facts, candidates, cand_facts=None, raw_history=None):
    candidate_lines = []
    for idx, mid in enumerate(candidates, start=1):
        line = f"{idx}. {MOVIE_LOOKUP.get(mid, f'Unknown movie ({mid})')}"
        if ARM == "facts" and cand_facts is not None:
            cf = cand_facts.get(mid) or []
            if cf: line += "\n   facts: " + "; ".join(cf)          # candidate_info: nothing is shown when there is no fact
        candidate_lines.append(line)
    candidates_str = "\n".join(candidate_lines)
    n = len(candidates)
    if ARM == "facts":
        facts_str = "\n".join(f"- {fact}" for fact in facts) if facts else "- no relevant facts retrieved"
        return f"""You are a movie recommendation assistant. Score how well EACH candidate below matches this user, based on the conversation and the facts retrieved from a movie knowledge graph.

Conversation so far:
{dialogue_history}

Relevant facts retrieved from a movie knowledge graph:
{facts_str}

Candidate movies (numbered list, {n} total):
{candidates_str}

For EACH candidate above, output one JSON object with exactly these three fields:
- "index": the candidate's number (1 to {n})
- "score": a relevance score from 0.0 to 1.0, based on (a) how well it matches the retrieved facts and (b) how well it matches the intent of the user's most recent message
- "cause": one short sentence naming which specific fact or intent signal drove the score

Respond with ONLY a JSON array containing exactly {n} such objects, one per candidate, in order. No explanation, no extra text outside the array.
"""
    extra = ""
    if ARM == "memory":
        mem = memory_lines(raw_history)
        extra = "\nUser's stated preferences:\n" + ("\n".join(f"- {m}" for m in mem) if mem else "(no clear preferences stated yet)") + "\n"
    basis = {"memory": "(a) how well it matches the user's stated preferences and the conversation and (b) how well it matches the intent of the user's most recent message",
             "conv": "(a) how well it follows from the conversation and (b) how well it matches the intent of the user's most recent message"}[ARM]
    cause = {"memory": "which preference or intent signal drove the score", "conv": "which signal in the conversation drove the score"}[ARM]
    return f"""You are a movie recommendation assistant. Score how well EACH candidate below matches this user, based on the conversation{" and the user's stated preferences" if ARM == "memory" else ""}.

Conversation so far:
{dialogue_history}
{extra}
Candidate movies (numbered list, {n} total):
{candidates_str}

For EACH candidate above, output one JSON object with exactly these three fields:
- "index": the candidate's number (1 to {n})
- "score": a relevance score from 0.0 to 1.0, based on {basis}
- "cause": one short sentence naming {cause}

Respond with ONLY a JSON array containing exactly {n} such objects, one per candidate, in order. No explanation, no extra text outside the array.
"""

def instance_inputs(inst):
    if ARM != "facts":
        return prep_history(inst["dialogue_history"]), [], None
    q = qrec[inst["instance_id"]]
    return prep_history(inst["dialogue_history"]), list(q["retrieved_evidence"]), q["candidate_facts"]

def make_chunks(candidates):
    seed = int(hashlib.md5("|".join(candidates).encode()).hexdigest(), 16) % (2**32)
    perm = list(range(len(candidates)))
    if SHUFFLE_CANDIDATES: random.Random(seed).shuffle(perm)
    shown = [candidates[i] for i in perm]
    starts = list(range(0, len(shown), CHUNK_SIZE))
    return perm, starts, [shown[s:s + CHUNK_SIZE] for s in starts]

if ARGS.dry_run:
    inst = RUN[0]; hist, facts, cf = instance_inputs(inst); pool = kbrd_pool[inst["instance_id"]]
    perm, starts, chunks = make_chunks(pool)
    p = build_scoring_prompt(hist, facts, chunks[0], cf, inst["dialogue_history"])
    print("\n=== first prompt of", inst["instance_id"], f"({len(p)} characters, {len(chunks)} chunks) ===\n" + p)
    print("targets in pool:", sorted(set(inst["ground_truth_items"]) & set(pool)), "| dialogue-fact lines:", len(facts))
    print("arm:", ARM, "| memory lines of this instance:", memory_lines(inst["dialogue_history"]) if ARM == "memory" else "n/a")
    print("DRY RUN OK"); sys.exit(0)

# ---------------- model ----------------
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
assert torch.cuda.is_available(), "No GPU visible: run this inside a GPU job"
import transformers
print("transformers", transformers.__version__)
assert transformers.__version__ == "4.46.3", "Install transformers==4.46.3 (the version all earlier runs used)"
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
_LOAD = ARGS.model_path or MODEL_ID
tokenizer = AutoTokenizer.from_pretrained(_LOAD)
model = AutoModelForCausalLM.from_pretrained(_LOAD, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16), device_map="cuda:0")
model.eval()
_fr, _tt = torch.cuda.mem_get_info()
print(f"Loaded {MODEL_ID}; GPU memory used: {torch.cuda.memory_allocated()/1e9:.1f} GB | free on the card {_fr/1e9:.2f} of {_tt/1e9:.2f} GB (a low value here means another process shares this GPU)", flush=True)

import re as regex_module
_prefill_ids = tokenizer(PREFILL, add_special_tokens=False)["input_ids"]
_bad_words_ids = []
for w in ["null", " null", "\n null"]:
    ids = tokenizer(w, add_special_tokens=False)["input_ids"]
    if ids and tokenizer.decode(ids).strip() == "null" and ids not in _bad_words_ids:
        _bad_words_ids.append(ids)
_pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
_ctx = getattr(model.config, "max_position_embeddings", None)
CONTEXT_LIMIT = _ctx if isinstance(_ctx, int) and 0 < _ctx <= 200_000 else 4096

def encode_prompt(prompt):
    enc = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_dict=True)
    ids = enc["input_ids"]
    if ids and isinstance(ids[0], list): ids = ids[0]
    return list(ids) + list(_prefill_ids)

_cur_max_seqs = [ARGS.batch_chunks]

FIRST_CAP = 900
BATCH_STATS = {"oom_retries": 0, "max_seqs_used": 0, "cap_reruns": 0}
def _sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()
def _drop_cache():
    # transformers keeps the last KV cache on the model (model._cache) and only replaces it AFTER building the next one, so the old and new caches coexist: on an 8 GB card with Gemma
    # this runs out of memory and, after one failure, every later call fails too. Dropping it after every call removes that. It only frees memory; it does not change any result.
    if hasattr(model, "_cache"):
        try: del model._cache
        except Exception: model._cache = None
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
def _generate_group(id_lists, max_new_tokens, first_cap=FIRST_CAP):
    L = max(len(x) for x in id_lists)
    input_ids = torch.full((len(id_lists), L), _pad_id, dtype=torch.long)
    attn = torch.zeros((len(id_lists), L), dtype=torch.long)
    for i, x in enumerate(id_lists):
        input_ids[i, L - len(x):] = torch.tensor(x, dtype=torch.long)
        attn[i, L - len(x):] = 1
    full_max_new = max(256, min(max_new_tokens, CONTEXT_LIMIT - L - 32))
    # The KV cache is allocated for prompt + max_new_tokens and on an 8 GB card the full 1500 does not fit next to Gemma. Greedy decoding gives the same text whatever the cap, as long as the
    # answer ends before the cap, so we first generate with a shorter cap and redo with the full cap any prompt that ran into the short one.
    effective_max_new = min(full_max_new, first_cap) if first_cap else full_max_new
    kw = dict(input_ids=input_ids.to(model.device), attention_mask=attn.to(model.device), max_new_tokens=effective_max_new, do_sample=False,
              pad_token_id=tokenizer.eos_token_id, stop_strings=STOP_STRINGS, tokenizer=tokenizer)
    if _bad_words_ids: kw["bad_words_ids"] = _bad_words_ids
    with torch.no_grad():
        out = model.generate(**kw)
    _drop_cache()
    gen = out[:, L:]
    texts = [PREFILL + tokenizer.decode(out[i, L:], skip_special_tokens=True) for i in range(len(id_lists))]
    if effective_max_new < full_max_new:
        for i in range(len(id_lists)):
            if int((gen[i] != tokenizer.eos_token_id).sum().item()) >= effective_max_new:   # did not finish inside the short cap: redo with the full cap
                texts[i] = _generate_group([id_lists[i]], max_new_tokens, first_cap=None)[0]
                BATCH_STATS["cap_reruns"] += 1
    return texts

import gc
class InstanceDoesNotFit(Exception): pass
def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
def generate_batch(prompts, max_new_tokens=MAX_NEW_TOKENS):
    id_lists = [encode_prompt(p) for p in prompts]
    raws = [None] * len(id_lists); pos = 0; limit = _cur_max_seqs[0]
    while pos < len(id_lists):
        size = max(1, min(limit, len(id_lists) - pos))
        oom = False
        try:
            outs = _generate_group(id_lists[pos:pos + size], max_new_tokens)
        except Exception as e:                 # on torch 2.15 a CUDA out-of-memory inside generate can arrive as torch.AcceleratorError
            if not is_oom(e): raise
            oom = True
        if oom:                                 # handled outside the except block so the failed call's tensors can really be freed
            _drop_cache()
            if size == 1: raise InstanceDoesNotFit("one prompt does not fit")
            limit = max(1, size // 2); _cur_max_seqs[0] = limit
            BATCH_STATS["oom_retries"] += 1
            print(f"  [out of memory] lowering batch to {limit} prompts per generate call", flush=True)
            continue
        raws[pos:pos + size] = outs
        BATCH_STATS["max_seqs_used"] = max(BATCH_STATS["max_seqs_used"], size)
        pos += size
    return raws

def parse_scores(raw_output, num_candidates):
    index_hits = regex_module.findall(r'"index\w*"\s*:\s*(\d+)', raw_output)
    score_hits = regex_module.findall(r'"score"\s*:\s*([0-9.]+)', raw_output)
    cause_hits = regex_module.findall(r'"cause"\s*:\s*"([^"]*)"', raw_output)
    n = min(len(index_hits), len(score_hits), len(cause_hits))
    scores, causes = {}, {}
    for i in range(n):
        try:
            idx, score, cause = int(index_hits[i]), float(score_hits[i]), cause_hits[i]
        except ValueError:
            continue
        if 1 <= idx <= num_candidates and 0.0 <= score <= 1.0:
            scores[idx] = score; causes[idx] = cause
    return scores, causes

def score_and_rank_candidates(dialogue_history, facts, candidates, cand_facts, raw_history=None):
    perm, starts, chunks = make_chunks(candidates)
    prompts = [build_scoring_prompt(dialogue_history, facts, ch, cand_facts, raw_history) for ch in chunks]
    raws = generate_batch(prompts)
    scores_all, causes_all = {}, {}
    for start, ch, raw in zip(starts, chunks, raws):
        s, c = parse_scores(raw, len(ch))
        for local_idx, val in s.items():
            orig_pos = perm[start + local_idx - 1] + 1
            scores_all[orig_pos] = val; causes_all[orig_pos] = c[local_idx]
    slot_of = {orig0: j for j, orig0 in enumerate(perm)}
    scored = [(mid, scores_all.get(i, 0.0), causes_all.get(i, "(not scored by model)")) for i, mid in enumerate(candidates, start=1)]
    order = sorted(range(len(candidates)), key=lambda i0: (-scored[i0][1], slot_of[i0]))
    ranked_ids = [scored[i0][0] for i0 in order]
    per_candidate = [{"candidate_id": m, "score": sc, "cause": ca} for m, sc, ca in scored]
    return ranked_ids, per_candidate, "\n---\n".join(raws), len(scores_all)

# ---------------- run ----------------
ARM_TAG = {"facts": "candidate_info", "memory": "memory", "conv": "conv"}[ARM]
tag = f"{MODEL_SLUG}_{INPUT_MODE}_pool{POOL_SIZE}_reachable_{ARM_TAG}_heldout{ARGS.tag_suffix}"
out_file = f"{OUT}/rag_scored_batched_{tag}.jsonl"
done = {json.loads(l)["instance_id"] for l in open(out_file, encoding="utf-8") if l.strip()} if os.path.exists(out_file) else set()
print(f"{out_file}\n{len(done)} already done of {len(RUN)}", flush=True)
t_run = time.time(); n_new = 0; n_skip_in_row = 0
for inst in RUN:
    iid = inst["instance_id"]
    if iid in done: continue
    pool = kbrd_pool[iid]
    hist, facts, cf = instance_inputs(inst)
    start = time.time()
    try:
        ranked, per_cand, raw, n_scored = score_and_rank_candidates(hist, facts, pool, cf, inst["dialogue_history"])
    except InstanceDoesNotFit:                 # does not fit even with one prompt per call: leave it out, list it, run it later on a bigger GPU
        _drop_cache(); n_skip_in_row += 1
        with open(out_file.replace(".jsonl", "_oom_skipped.txt"), "a", encoding="utf-8") as _fo: _fo.write(iid + "\n")
        print(f"  [skipped: out of memory with one prompt] {iid}", flush=True)
        if n_skip_in_row >= 4: sys.exit("STOPPED: 4 instances in a row did not fit in GPU memory. Nothing was lost; fix the cause and resubmit (the run resumes).")
        continue
    n_skip_in_row = 0
    latency_ms = (time.time() - start) * 1000
    with open(out_file, "a", encoding="utf-8") as fo:
        fo.write(json.dumps({"instance_id": iid, "model": MODEL_ID, "input_mode": INPUT_MODE, "pool_size": POOL_SIZE,
                             "ranked_items": ranked, "response": json.dumps(per_cand), "retrieved_evidence": facts,
                             "latency_ms": latency_ms, "n_scored": n_scored, "n_candidates": len(pool),
                             "batch_chunks": _cur_max_seqs[0], "arm": ARM, "facts_mode": FACTS_MODE if ARM == "facts" else None, "candidate_facts": cf,
                             "facts_source": "copied from the Qwen2.5-7B held-out run" if ARM == "facts" else None}) + "\n")
        fo.flush(); os.fsync(fo.fileno())
    done.add(iid); n_new += 1
    if n_new % 5 == 0 or n_new <= 3:
        el = (time.time() - t_run) / 60
        left = (len(RUN) - len(done)) * el / n_new
        print(f"[{len(done)}/{len(RUN)}] {iid} | {latency_ms/1000:.0f}s | elapsed {el:.1f} min | est. remaining {left:.0f} min", flush=True)
print("Finished.", BATCH_STATS)
