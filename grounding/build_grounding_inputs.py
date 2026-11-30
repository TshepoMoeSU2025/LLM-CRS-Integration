#!/usr/bin/env python
"""Builds grounding_inputs.json: everything the GPU notebook needs, from the saved outputs of the main experiments (CPU only).

ReDial   : the 450 held-out instances (target in KBRD's pool of 50). Top-1 item of the Memory, conversation-only and facts arms of the per-candidate
           reranker (Gemma-2-9B-it, Qwen2.5-7B-Instruct), top-1 of KBRD, and two controls (the gold target, a random pool item).
           The seeker's memory block is rebuilt with the rule of Section 3.5.3.
OpenDialKG: the 500 fresh instances. Top-1 item of the Memory and graph-facts arms (Qwen, Gemma), top-1 of the KBRD-style recommender (ranking the pool),
           the same two controls, and the graph facts (at most two) for every top-1 item of the facts arm.

Usage
    python build_grounding_inputs.py INPUT_DIR WORK_DIR

INPUT_DIR holds the saved experiment files (plain names, no upload prefixes):
    movies_with_mentions.csv
    eval_instances_turnlevel_FROZEN_v1.jsonl
    rag_scored_batched_qwen25-7b-instruct_clean_pool50_reachable_candidate_info_heldout.jsonl
    kbrd_predictions_turnlevel_filtered.jsonl
    opendialkg_kbrd.zip                     (contains opendialkg_kbrd/kbrd_style_fresh_predictions.jsonl)
    odgen_top1.json                         (top-1 item of each OpenDialKG arm, by instance)
WORK_DIR holds
    rdruns/rdarm_<model>_<arm>_s*/*.jsonl   (cluster shards of the ReDial arms)
    rdruns/rdrr_gemma_s*/*.jsonl            (Gemma facts arm)
    opendialkg_prep/opendialkg_test_fresh_500.jsonl
    opendialkg/opendialkg_triples.txt
    judge/judge_items.jsonl                 (items of the earlier rubric judge; gives the 100 CoRE-lite OpenDialKG instance ids)
and receives grounding_inputs.json.

Cleanup note: the file locations above replace absolute paths of the original working session. The logic is unchanged.
"""
import json, re, html, csv, glob, ast, random, hashlib, collections, zipfile, sys, os

if len(sys.argv) != 3:
    sys.exit(__doc__)
D = sys.argv[1].rstrip("/") + "/"      # saved experiment files
G = sys.argv[2].rstrip("/") + "/"      # working folder
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

BACKCHANNEL = re.compile(r"^(hi( there)?|hello( there)?|greetings?|hey|thanks?( you)?( so much| a lot)?|thank you( for (the )?(help|helping me|suggestions?))?|ok(ay)?|good ?bye|bye|have a (good|great|nice) (day|one|night)|you too|sounds good|will do|lol|haha|how are you\??|i'?m good!?|good)\W*$", re.I)
def split_turns(h): return [p.strip() for p in re.split(r'(?=(?:INITIATOR/SEEKER|RESPONDENT/RECOMMENDER):)', h) if p.strip()]
def recent_turns(h, n=6): return split_turns(h)[-n:]
def rng_for(iid, tag): return random.Random(int(hashlib.md5(f"{tag}|{iid}".encode()).hexdigest()[:8], 16))

# ------------------------------------------------------------------ ReDial
MOVIE = {}
with open(D + "movies_with_mentions.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f): MOVIE[row["movieId"]] = re.sub(r"\s+", " ", row["movieName"]).strip()
def clean_history(h):
    h = html.unescape(h)
    return re.sub(r'@(\d+)', lambda m: '"%s"' % MOVIE[m.group(1)] if m.group(1) in MOVIE else "a movie", h)
def rd_memory(history):
    seen, out = set(), []
    for p in split_turns(history):
        if not p.startswith("INITIATOR/SEEKER:"): continue
        t = clean_history(p[len("INITIATOR/SEEKER:"):]).strip(); k = t.lower()
        if not t or BACKCHANNEL.match(k) or k in seen: continue
        seen.add(k); out.append(t)
    return out[-10:]

sample = {r["instance_id"]: r for r in load(D + "eval_instances_turnlevel_FROZEN_v1.jsonl")}
def first_ranked(pattern):
    out = {}
    for f in sorted(glob.glob(G + pattern)):
        for r in load(f):
            ri = r["ranked_items"]
            if isinstance(ri, str): ri = ast.literal_eval(ri)
            out[r["instance_id"]] = [str(x) for x in ri]
    return out
arms = {
    "gemma_memory": first_ranked("rdruns/rdarm_gemma_memory_s*/*.jsonl"),
    "gemma_conv":   first_ranked("rdruns/rdarm_gemma_conv_s*/*.jsonl"),
    "gemma_facts":  first_ranked("rdruns/rdrr_gemma_s*/*.jsonl"),
    "qwen_memory":  first_ranked("rdruns/rdarm_qwen_memory_s*/*.jsonl"),
    "qwen_conv":    first_ranked("rdruns/rdarm_qwen_conv_s*/*.jsonl"),
}
qf = {}
for r in load(D + "rag_scored_batched_qwen25-7b-instruct_clean_pool50_reachable_candidate_info_heldout.jsonl"):
    ri = r["ranked_items"]; ri = ast.literal_eval(ri) if isinstance(ri, str) else ri
    qf[r["instance_id"]] = [str(x) for x in ri]
arms["qwen_facts"] = qf
kb = {}
for r in load(D + "kbrd_predictions_turnlevel_filtered.jsonl"):
    ri = r["ranked_items"]; kb[r["instance_id"]] = [str(x) for x in (ast.literal_eval(ri) if isinstance(ri, str) else ri)]
for k, v in arms.items(): print("ReDial arm", k, len(v))
held = sorted(set.intersection(*[set(v) for k, v in arms.items() if k.startswith("gemma")]))
print("ReDial held-out instances with all Gemma arms:", len(held))
RD = []
for iid in held:
    s = sample[iid]; gold = [str(g) for g in ast.literal_eval(s["ground_truth_items"])] if isinstance(s["ground_truth_items"], str) else [str(g) for g in s["ground_truth_items"]]
    pool = kb[iid][:50]
    others = [m for m in pool if m not in gold]
    rnd = rng_for(iid, "random").choice(others) if others else None
    items = {k: MOVIE.get(v[iid][0]) for k, v in arms.items() if iid in v and v[iid]}
    items["kbrd"] = MOVIE.get(pool[0]); items["gold"] = MOVIE.get(gold[0]); items["random_pool"] = MOVIE.get(rnd)
    RD.append({"instance_id": iid, "memory": rd_memory(s["dialogue_history"]), "context": [clean_history(t) for t in recent_turns(s["dialogue_history"])], "items": items})
print("ReDial:", len(RD), "with empty memory:", sum(1 for r in RD if not r["memory"]), "| mean memory lines", round(sum(len(r["memory"]) for r in RD) / len(RD), 2))

# ------------------------------------------------------------------ OpenDialKG
fresh = {r["instance_id"]: r for r in load(G + "opendialkg_prep/opendialkg_test_fresh_500.jsonl")}
top1 = json.load(open(D + "odgen_top1.json"))
z = zipfile.ZipFile(D + "opendialkg_kbrd.zip")
kbs = {}
for l in z.open("opendialkg_kbrd/kbrd_style_fresh_predictions.jsonl"):
    r = json.loads(l); v = r["kbrd_in_pool_ranked"]; v = ast.literal_eval(v) if isinstance(v, str) else v
    kbs[r["instance_id"]] = v
core_ids = [r["instance_id"] for r in load(G + "judge/judge_items.jsonl") if r["domain"] == "opendialkg" and r["condition"] == "reference"]
print("CoRE-lite OpenDialKG ids:", len(core_ids))

def lst(x): return ast.literal_eval(x) if isinstance(x, str) else x
def od_memory(history):
    seen, out = set(), []
    for p in split_turns(history):
        if not p.startswith("INITIATOR/SEEKER:"): continue
        t = html.unescape(p[len("INITIATOR/SEEKER:"):]).strip(); k = t.lower()
        if not t or BACKCHANNEL.match(k) or k in seen: continue
        seen.add(k); out.append(t)
    return out[-10:]

need = set(top1["qwen_rag"]) & set(top1["gemma_rag"]) & set(top1["qwen_memory"]) & set(top1["gemma_memory"]) & set(kbs) & set(fresh)
print("OpenDialKG instances with all arms:", len(need))
seeds_needed = {s for i in need for s in lst(fresh[i]["linked_entities"])}
FACTS = collections.defaultdict(list)
for line in open(G + "opendialkg/opendialkg_triples.txt", encoding="utf-8"):
    s, r, o = line.rstrip("\n").split("\t")
    if s in seeds_needed and len(FACTS[(s, o)]) < 2 and r not in FACTS[(s, o)]: FACTS[(s, o)].append(r)
def cand_facts(cand, seeds):
    out = []
    for s in seeds:
        for r in FACTS.get((s, cand), ()):
            out.append(f"{s} --{r.lstrip('~')}--> {cand}" if not r.startswith("~") else f"{cand} --{r.lstrip('~')}--> {s}")
    return out[:2]

OD = []
for iid in sorted(need):
    x = fresh[iid]; seeds = lst(x["linked_entities"]); pool = lst(x["pool50"])[:50]; gold = lst(x["ground_truth_items"])[0]
    others = [c for c in pool if c != gold]
    rnd = rng_for(iid, "random").choice(others) if others else None
    items = {k: top1[k][iid] for k in ("qwen_memory", "qwen_rag", "gemma_memory", "gemma_rag")}
    items["kbrd_style"] = kbs[iid][0] if kbs[iid] else None; items["gold"] = gold; items["random_pool"] = rnd
    facts = {k: cand_facts(items[k], seeds) for k in ("qwen_rag", "gemma_rag")}
    OD.append({"instance_id": iid, "memory": od_memory(x["dialogue_history"]), "context": recent_turns(x["dialogue_history"]), "items": items, "facts": facts,
               "linked": seeds, "core_lite": iid in set(core_ids)})
print("OpenDialKG:", len(OD), "with empty memory:", sum(1 for r in OD if not r["memory"]), "| core-lite:", sum(r["core_lite"] for r in OD))
print("top-1 facts-arm items with no fact: qwen", sum(1 for r in OD if not r["facts"]["qwen_rag"]), "gemma", sum(1 for r in OD if not r["facts"]["gemma_rag"]))

json.dump({"redial": RD, "opendialkg": OD}, open(G + "grounding_inputs.json", "w", encoding="utf-8"), ensure_ascii=False)
print("wrote grounding_inputs.json", os.path.getsize(G + "grounding_inputs.json") // 1024, "KB")
