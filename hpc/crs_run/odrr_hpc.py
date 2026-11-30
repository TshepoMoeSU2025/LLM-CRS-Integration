#!/usr/bin/env python
"""Per-candidate LLM reranker on OpenDialKG (arm facts = RAG-style graph facts / memory = the seeker's earlier lines / conv = conversation only), as a plain script for the HPC cluster.

Same scorer, prompt, pool, chunking and frozen settings as OPENDIALKG_reranker_FRESH_KAGGLE.ipynb (converted cell by cell).
Resumable: records are appended after every instance and instances already in the output file are skipped.

Orders (scores do not depend on the order; each instance is scored alone with a seed from its own candidates):
  reachable_first  instances whose target is inside the pool first, then the others   (the notebooks' order)
  reverse          the same two blocks, each reversed: a second session working from the other end
Example (smoke test):  python odrr_hpc.py --data-dir $DATA --out-dir $OUT --n-run 3 --tag-suffix _smoke
"""
import argparse, os, sys, glob, shutil, json, time
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True, help="folder holding opendialkg_test_fresh_500.jsonl (or opendialkg_sample_500.jsonl) and opendialkg_triples.txt (searched recursively)")
ap.add_argument("--out-dir", required=True, help="output folder; the run writes odrr_<model>_<tag>_<arm>_pool<K>.jsonl here")
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
ap.add_argument("--test-set", default="fresh", choices=["fresh", "original"])
ap.add_argument("--arm", default="facts", choices=["facts", "conv", "memory"])
ap.add_argument("--order", default="reachable_first", choices=["reachable_first", "reverse"])
ap.add_argument("--shard", default="", help="K/N: run only every N-th instance of the chosen order, starting at K (0-based), so N jobs share the work without overlap; give each job its own --tag-suffix")
ap.add_argument("--n-run", type=int, default=0, help="score only the first N instances of the chosen order (0 = all); for smoke tests")
ap.add_argument("--tag-suffix", default="", help="added to the output file tag, e.g. _rev for a reverse session or _smoke for a test")
ap.add_argument("--resume-from", nargs="*", default=[], help="partial odrr_*.jsonl files to copy into the output folder first (same file name = resume)")
ap.add_argument("--model-path", default="", help="local folder holding the weights of --model (used only to load tokenizer and weights; the model id in --model still names the output file and the records)")
ap.add_argument("--skip-from", nargs="*", default=[], help="odrr_*.jsonl files from another session (e.g. Colab) whose instances are already done: they are removed from this run and not copied; merge the files afterwards")
ap.add_argument("--no-quant", action="store_true", help="load the model in 16-bit instead of 4-bit (needs ~16 GB GPU memory). Scores differ slightly from the 4-bit runs: never merge such a file with 4-bit files")
ARGS = ap.parse_args()

# ---- settings (FROZEN, as in the notebooks) ----
MODEL_ID = ARGS.model; STAGE = "test"; TEST_SET = ARGS.test_set; ARM = ARGS.arm
POOL_K = 50; CHUNK_SIZE = 10; BATCH_CHUNKS = 5; MAX_NEW_TOKENS = 1500; FIRST_CAP = 900; N_RUN = None; REACHABLE_FIRST = True; RRF_ALPHA = 0.5
FILE_TAG = ("test_fresh" if TEST_SET == "fresh" else "test") + ARGS.tag_suffix
MODEL_SLUG = MODEL_ID.split("/")[-1].lower().replace(".", "")

# ---- files ----
want = {"fresh": "opendialkg_test_fresh_500.jsonl", "sample": "opendialkg_sample_500.jsonl", "triples": "opendialkg_triples.txt"}
paths = {}
for dirpath, _, filenames in os.walk(ARGS.data_dir):
    for f in filenames:
        for k, name in want.items():
            if f == name: paths[k] = os.path.join(dirpath, f)
for k in ("triples", "fresh" if TEST_SET == "fresh" else "sample"):
    assert k in paths, f"{want[k]} not found under {ARGS.data_dir}"
    print("OK     ", k, "->", paths[k])
OUT = ARGS.out_dir; os.makedirs(OUT, exist_ok=True)
for p in ARGS.resume_from:
    dst = os.path.join(OUT, os.path.basename(p))
    if not os.path.exists(dst): shutil.copy(p, dst)
for p in sorted(glob.glob(OUT + "/odrr_*.jsonl")):
    print("  ", os.path.basename(p), sum(1 for l in open(p, encoding="utf-8") if l.strip()), "records already saved")

# ---- model ----
# ---- LOAD MODEL BEGIN ----
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
assert torch.cuda.is_available(), "No GPU visible: run this inside a GPU job"
import transformers
print("transformers", transformers.__version__)
assert transformers.__version__ == "4.46.3", "Install transformers==4.46.3 (the version all earlier runs used)"
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
_LOAD = ARGS.model_path or MODEL_ID
tokenizer = AutoTokenizer.from_pretrained(_LOAD)
if ARGS.no_quant:
    model = AutoModelForCausalLM.from_pretrained(_LOAD, torch_dtype=torch.float16, device_map="cuda:0")
else:
    model = AutoModelForCausalLM.from_pretrained(_LOAD, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16), device_map="cuda:0")
model.eval()
print(f"Loaded {MODEL_ID}; GPU memory used: {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)
# ---- LOAD MODEL END ----

# ---- DATA ----
# DATA
import json, re, html, time, random, hashlib, unicodedata, collections
import numpy as np
assert STAGE in ("dev", "test") and ARM in ("facts", "conv", "memory")
def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
ITEMS = load(paths["val"] if STAGE == "dev" else paths["fresh" if TEST_SET == "fresh" else "sample"])
RUN = ITEMS[:N_RUN] if N_RUN else ITEMS
print(f"stage {STAGE}, arm {ARM}: {len(RUN)} instances | pool sizes: mean {np.mean([len(x['pool50'][:POOL_K]) for x in RUN]):.1f}, empty {sum(len(x['pool50'])==0 for x in RUN)} | prompts needed: about {sum(-(-len(x['pool50'][:POOL_K])//CHUNK_SIZE) for x in RUN)}")

def _fold(t):
    t = unicodedata.normalize("NFKD", html.unescape(str(t)))
    return "".join(c for c in t if not unicodedata.combining(c)).lower()
def norm(t):
    t = _fold(t)
    t = re.sub(r"\s*\([^)]*\)\s*$", "", t)
    t = re.sub(r"[^a-z0-9 ]", " ", t.replace("&", " and "))
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(?:the|a|an) (?=\S)", "", t)
    t = re.sub(r"(?<=\S) (?:a f c|f c|afc|fc)$", "", t)
    return t
def norm_text(t):
    t = re.sub(r"[^a-z0-9 ]", " ", _fold(t).replace("&", " and "))
    return " " + re.sub(r"\s+", " ", t).strip() + " "
def names_of(entities):
    out, seen = [], set()
    for e in entities:
        n = norm(e)
        if n and n not in seen: seen.add(n); out.append(n)
    return out
def split_turns(history):
    return [p.strip() for p in re.split(r'(?=(?:INITIATOR/SEEKER|RESPONDENT/RECOMMENDER):)', history) if p.strip()]
def conversation_text(history):
    out = []
    for part in split_turns(history):
        if part.startswith("INITIATOR/SEEKER:"): out.append("User: " + part[len("INITIATOR/SEEKER:"):].strip())
        elif part.startswith("RESPONDENT/RECOMMENDER:"): out.append("Assistant: " + part[len("RESPONDENT/RECOMMENDER:"):].strip())
        else: out.append(part)
    return "\n".join(out)

# ---- Memory arm: the seeker's own earlier lines (same cleaning as the ReDial Memory architecture: greetings, thanks, goodbyes and exact duplicates removed) ----
BACKCHANNEL = re.compile(r"^(hi( there)?|hello( there)?|greetings?|hey|thanks?( you)?( so much| a lot)?|thank you( for (the )?(help|helping me|suggestions?))?|ok(ay)?|good ?bye|bye|have a (good|great|nice) (day|one|night)|you too|sounds good|will do|lol|haha|how are you\??|i'?m good!?|good)\W*$", re.I)
def seeker_lines(history):
    out = []
    for part in split_turns(history):
        if part.startswith("INITIATOR/SEEKER:"):
            text = html.unescape(part[len("INITIATOR/SEEKER:"):]).strip()
            if text: out.append(text)
    return out
def memory_lines(history):
    seen, out = set(), []
    for m in seeker_lines(history):
        k = m.strip().lower()
        if BACKCHANNEL.match(k) or k in seen: continue
        seen.add(k); out.append(m)
    return out

# graph facts linking a recognised entity (subject) to a candidate (object); only lines whose subject is a recognised entity are kept
FACTS = collections.defaultdict(list)
if ARM == "facts":
    seeds_needed = {s for x in RUN for s in x["linked_entities"]}
    t0 = time.time(); n_lines = 0
    for line in open(paths["triples"], encoding="utf-8"):
        s, r, o = line.rstrip("\n").split("\t"); n_lines += 1
        if s in seeds_needed and len(FACTS[(s, o)]) < 2 and r not in FACTS[(s, o)]:
            FACTS[(s, o)].append(r)
    print(f"read {n_lines} triples in {time.time()-t0:.0f}s; facts kept for {len(FACTS)} (entity, candidate) pairs")
def candidate_facts(cand, seeds):
    out = []
    for s in seeds:
        for r in FACTS.get((s, cand), ()):
            out.append(f"{s} --{r.lstrip('~')}--> {cand}" if not r.startswith("~") else f"{cand} --{r.lstrip('~')}--> {s}")
    return out[:2]

if REACHABLE_FIRST and STAGE == "test":      # stable reorder: instances whose target is in the pool first (scores do not depend on order)
    _reach = [norm(x["ground_truth_items"][0]) in set(names_of(x["pool50"][:POOL_K])) for x in RUN]
    RUN = [x for x, r in zip(RUN, _reach) if r] + [x for x, r in zip(RUN, _reach) if not r]
    print(f"order: {sum(_reach)} instances with the target in the pool first, then {len(_reach) - sum(_reach)} without")

# ---- order for this session (applied after the notebooks' reachable-first order) ----
_n_reach = sum(_reach)
if ARGS.order == "reverse":
    RUN = RUN[:_n_reach][::-1] + RUN[_n_reach:][::-1]
    print("order: reverse (reachable block reversed, then the others reversed)")
if ARGS.shard:
    _k, _n = map(int, ARGS.shard.split("/")); assert 0 <= _k < _n
    RUN = [x for i0, x in enumerate(RUN) if i0 % _n == _k]; print(f"shard {_k}/{_n}: {len(RUN)} instances")
if ARGS.skip_from:
    _skip = set()
    for _p in ARGS.skip_from:
        for _l in open(_p, encoding="utf-8"):
            if _l.strip():
                try: _skip.add(json.loads(_l)["instance_id"])
                except Exception: pass
    _b = len(RUN); RUN = [x for x in RUN if x["instance_id"] not in _skip]; print(f"skip-from: {_b - len(RUN)} instances already done elsewhere, {len(RUN)} left for this job")
if ARGS.n_run: RUN = RUN[:ARGS.n_run]; print(f"smoke test: first {len(RUN)} instances of this order")

# ---- SCORING ----
# SCORING
PREFILL = '[\n  {\n    "index": 1,\n    "score":'
STOP_STRINGS = ["\n]"]
def build_prompt(inst, chunk):
    n = len(chunk); seeds = inst["linked_entities"]
    conv = conversation_text(inst["dialogue_history"])
    ents = "; ".join(seeds) if seeds else "(none recognised)"
    lines = []
    for idx, c in enumerate(chunk, start=1):
        line = f"{idx}. {c}"
        if ARM == "facts":
            cf = candidate_facts(c, seeds)
            line += ("\n   facts: " + "; ".join(cf)) if cf else "\n   facts: no direct link to the entities in the conversation"
        lines.append(line)
    cands = "\n".join(lines)
    basis = {"facts": "(a) the knowledge-graph facts linking it to the entities in the conversation and (b) the intent of the most recent message",
             "memory": "(a) how well it matches the user's stated preferences and the entities in the conversation and (b) the intent of the most recent message",
             "conv": "(a) how well it follows from the entities in the conversation and (b) the intent of the most recent message"}[ARM]
    cause = {"facts": "which fact or intent signal drove the score", "memory": "which preference or intent signal drove the score", "conv": "which signal in the conversation drove the score"}[ARM]
    extra = ""
    if ARM == "memory":
        mem = memory_lines(inst["dialogue_history"])
        extra = "\nUser's stated preferences:\n" + ("\n".join(f"- {m}" for m in mem) if mem else "(no clear preferences stated yet)") + "\n"
    return f"""You are a conversational assistant that talks about movies, books, music, sports and the people behind them{', using a knowledge graph' if ARM == 'facts' else ''}. Score how likely EACH candidate entity below is to be what you bring up in your next reply, based on the conversation{' and the knowledge-graph facts' if ARM == 'facts' else ''}{" and the user's stated preferences" if ARM == 'memory' else ''}.

Conversation so far:
{conv}

Entities recognised in the conversation: {ents}
{extra}
Candidate entities (numbered list, {n} total):
{cands}

For EACH candidate above, output one JSON object with exactly these three fields:
- "index": the candidate's number (1 to {n})
- "score": a score from 0.0 to 1.0 for how likely this entity is to be brought up next, based on {basis}
- "cause": one short sentence naming {cause}

Respond with ONLY a JSON array containing exactly {n} such objects, one per candidate, in order. No explanation, no extra text outside the array.
"""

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
BATCH_STATS = {"oom_retries": 0, "max_seqs_used": 0, "cap_reruns": 0}
_cur_max_seqs = [BATCH_CHUNKS]
METER = {}
def meter_reset(): METER.update(n_prompts=0, prompt_tokens=0, gen_tokens=0, generate_s=0.0)
meter_reset()
def _sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()
import gc
def _drop_cache():
    # transformers keeps the last KV cache on the model (model._cache) and only replaces it AFTER building the next one, so the old and new caches coexist: on an 8 GB card this
    # runs out of memory and, after one failure, every later call fails too. Dropping it after every call removes that. It only frees memory; it does not change any result.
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
    # Memory: the KV cache is allocated for prompt + max_new_tokens, and on an 8 GB card the full 1500 does not fit next to Gemma. Greedy decoding gives the same text whatever the cap,
    # as long as the answer ends before the cap, so we first generate with a shorter cap and redo (below) with the full cap any prompt that ran into the short one.
    effective_max_new = min(full_max_new, first_cap) if first_cap else full_max_new
    kw = dict(input_ids=input_ids.to(model.device), attention_mask=attn.to(model.device), max_new_tokens=effective_max_new, do_sample=False,
              pad_token_id=tokenizer.eos_token_id, stop_strings=STOP_STRINGS, tokenizer=tokenizer)
    if _bad_words_ids: kw["bad_words_ids"] = _bad_words_ids
    _sync(); t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**kw)
    _sync(); dt = time.perf_counter() - t0
    _drop_cache()
    gen = out[:, L:]
    METER["generate_s"] += dt; METER["n_prompts"] += len(id_lists)
    METER["prompt_tokens"] += sum(len(x) for x in id_lists)
    METER["gen_tokens"] += int((gen != tokenizer.eos_token_id).sum().item())
    texts = [PREFILL + tokenizer.decode(out[i, L:], skip_special_tokens=True) for i in range(len(id_lists))]
    if effective_max_new < full_max_new:
        for i in range(len(id_lists)):
            if int((gen[i] != tokenizer.eos_token_id).sum().item()) >= effective_max_new:   # did not finish inside the short cap: redo with the full cap
                texts[i] = _generate_group([id_lists[i]], max_new_tokens, first_cap=None)[0]
                BATCH_STATS["cap_reruns"] += 1
                METER["n_prompts"] -= 1; METER["prompt_tokens"] -= len(id_lists[i])
    return texts
def generate_batch(prompts, max_new_tokens=MAX_NEW_TOKENS):
    id_lists = [encode_prompt(p) for p in prompts]
    raws = [None] * len(id_lists); pos = 0; limit = _cur_max_seqs[0]
    while pos < len(id_lists):
        size = max(1, min(limit, len(id_lists) - pos))
        oom = False
        try:
            outs = _generate_group(id_lists[pos:pos + size], max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:                      # handled outside the except block so the failed call's tensors can really be freed
            _drop_cache()
            if size == 1: raise torch.cuda.OutOfMemoryError("one prompt does not fit")
            limit = max(1, size // 2); _cur_max_seqs[0] = limit; BATCH_STATS["oom_retries"] += 1
            print(f"  [out of memory] lowering batch to {limit} prompts per generate call")
            continue
        raws[pos:pos + size] = outs
        BATCH_STATS["max_seqs_used"] = max(BATCH_STATS["max_seqs_used"], size)
        pos += size
    return raws
def parse_scores(raw_output, num_candidates):
    index_hits = re.findall(r'"index\w*"\s*:\s*(\d+)', raw_output)
    score_hits = re.findall(r'"score"\s*:\s*([0-9.]+)', raw_output)
    cause_hits = re.findall(r'"cause"\s*:\s*"([^"]*)"', raw_output)
    n = min(len(index_hits), len(score_hits), len(cause_hits))
    scores = {}
    for i in range(n):
        try: idx, score = int(index_hits[i]), float(score_hits[i])
        except ValueError: continue
        if 1 <= idx <= num_candidates and 0.0 <= score <= 1.0: scores[idx] = score
    return scores
def score_and_rank(inst, candidates):
    seed = int(hashlib.md5("|".join(candidates).encode()).hexdigest(), 16) % (2**32)
    perm = list(range(len(candidates))); random.Random(seed).shuffle(perm)
    shown = [candidates[i] for i in perm]
    starts = list(range(0, len(shown), CHUNK_SIZE))
    chunks = [shown[s:s + CHUNK_SIZE] for s in starts]
    prompts = [build_prompt(inst, ch) for ch in chunks]
    raws = generate_batch(prompts)
    scores_all = {}
    for start, ch, raw in zip(starts, chunks, raws):
        for local_idx, val in parse_scores(raw, len(ch)).items():
            scores_all[perm[start + local_idx - 1] + 1] = val
    slot_of = {orig0: j for j, orig0 in enumerate(perm)}
    scored = [(c, scores_all.get(i, 0.0)) for i, c in enumerate(candidates, start=1)]
    order = sorted(range(len(candidates)), key=lambda i0: (-scored[i0][1], slot_of[i0]))
    return [scored[i0][0] for i0 in order], len(scores_all), prompts[0], [scored[i0][1] for i0 in order]
print("ready | arm:", ARM, "| batch chunks:", BATCH_CHUNKS, "| context limit:", CONTEXT_LIMIT)

# ---- RUN ----
# RUN
def read_records(path):
    out = {}
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try:
                r = json.loads(l); out[r["instance_id"]] = r
            except Exception: pass
    return out
out_file = f"{OUT}/odrr_{MODEL_SLUG}_{FILE_TAG}_{ARM}_pool{POOL_K}.jsonl"
if os.path.exists(out_file) and os.path.getsize(out_file) > 0:
    with open(out_file, "rb") as _f:
        _f.seek(-1, 2); _last = _f.read(1)
    if _last != b"\n":
        with open(out_file, "a", encoding="utf-8") as _f: _f.write("\n")
done = read_records(out_file)
todo = [i for i in RUN if i["instance_id"] not in done]
print(f"{out_file}\n{len(done)} already done, {len(todo)} to do")
t_run = time.time(); n_new = 0; n_skip_in_row = 0
for inst in todo:
    cands = inst["pool50"][:POOL_K]
    meter_reset()
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    skip = False
    try:
        if cands: ranked, n_sc, _, sc = score_and_rank(inst, cands)
        else: ranked, n_sc, sc = [], 0, []
    except torch.cuda.OutOfMemoryError:     # does not fit even with one prompt per call: leave it out, list it, and run it later on a bigger GPU
        skip = True
    if skip:
        _drop_cache()
        n_skip_in_row += 1
        with open(out_file.replace(".jsonl", "_oom_skipped.txt"), "a", encoding="utf-8") as _fo: _fo.write(inst["instance_id"] + "\n")
        print(f"  [skipped: out of memory with one prompt] {inst['instance_id']}", flush=True)
        if n_skip_in_row >= 4:            # a genuinely long instance is rare; several in a row means memory is not being released: stop instead of skipping everything
            sys.exit("STOPPED: 4 instances in a row did not fit in GPU memory. Nothing was lost; fix the cause and resubmit (the run resumes).")
        continue
    n_skip_in_row = 0
    total = time.perf_counter() - t0
    rec = {"instance_id": inst["instance_id"], "arm": ARM, "model": MODEL_ID, "stage": STAGE, "pool_k": POOL_K, "n_candidates": len(cands), "n_scored": n_sc,
           "ranked_names": ranked, "scores": sc, "total_s": total, "n_prompts": METER["n_prompts"], "prompt_tokens": METER["prompt_tokens"], "gen_tokens": METER["gen_tokens"],
           "generate_s": METER["generate_s"], "peak_alloc_gb": (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else None}
    with open(out_file, "a", encoding="utf-8") as fo:
        fo.write(json.dumps(rec) + "\n"); fo.flush(); os.fsync(fo.fileno())
    n_new += 1
    if n_new % 5 == 0 or n_new == len(todo):
        el = (time.time() - t_run) / 60
        print(f"[{len(done) + n_new}/{len(RUN)}] elapsed {el:.1f} min | est. remaining {(len(todo) - n_new) * el / n_new:.0f} min")
print("Finished.", BATCH_STATS)
