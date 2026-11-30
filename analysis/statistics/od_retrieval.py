import json, re, html, unicodedata, ast, collections, csv, sys
import numpy as np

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
def names_of(entities):
    out, seen = [], set()
    for e in entities:
        n = norm(e)
        if n and n not in seen: seen.add(n); out.append(n)
    return out

fresh=[json.loads(l) for l in open("opendialkg_prep/opendialkg_test_fresh_500.jsonl")]
# gold annotated paths: assistant rows of kg_paths.csv, action_index of the row = k of the instance id
paths=collections.defaultdict(list)
with open("opendialkg/opendialkg_processed_inspection/kg_paths.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["sender"]=="assistant":
            paths[int(row["session_id"])].append((int(row["action_index"]), ast.literal_eval(row["triples"])))
for s in paths: paths[s].sort()

# graph facts exactly as the reranker notebook built them
seeds_needed = {s for x in fresh for s in x["linked_entities"]}
FACTS = collections.defaultdict(list)
ALLREL = collections.defaultdict(set)
for line in open("opendialkg/opendialkg_triples.txt", encoding="utf-8"):
    s, r, o = line.rstrip("\n").split("\t")
    if s in seeds_needed:
        ALLREL[(s,o)].add(r)
        if len(FACTS[(s, o)]) < 2 and r not in FACTS[(s, o)]:
            FACTS[(s, o)].append(r)

def canon(s,r,o):
    return (o, r[1:], s) if r.startswith("~") else (s, r, o)
def shown_facts(cand, seeds):
    out=[]
    for s in seeds:
        for r in FACTS.get((s,cand),()): out.append((s,r,cand))
    return out[:2]
def all_facts(cand, seeds):
    out=[]
    for s in seeds:
        for r in sorted(ALLREL.get((s,cand),())): out.append((s,r,cand))
    return out

rows=[]; map_ok=0; map_n=0
for x in fresh:
    m=re.match(r"odkg_s(\d+)_k(\d+)", x["instance_id"]); sess,k=int(m.group(1)),int(m.group(2))
    tgt=norm(x["ground_truth_items"][0])
    plist=paths.get(sess,[])
    gold=None
    for a,t in plist:           # k is the action index of the assistant turn that carries the path
        if a==k: gold=t
    ok = gold is not None and norm(gold[-1][2])==tgt
    map_n+=1; map_ok+=ok
    pool=x["pool50"][:50]
    cand=[c for c in pool if norm(c)==tgt]
    reachable=bool(cand)
    rows.append(dict(id=x["instance_id"], reachable=reachable, gold=gold, mapped=ok, cand=cand[0] if cand else None, seeds=x["linked_entities"], hops=len(gold) if gold else None))
print("gold path mapped to the instance target:", map_ok, "of", map_n)
json.dump(rows, open("od_retrieval_rows.json","w"))

import pickle
res=[]
for r in rows:
    if not r["reachable"] or not r["mapped"]: continue
    Z={canon(*t) for t in r["gold"]}
    E=[canon(*t) for t in shown_facts(r["cand"], r["seeds"])]
    A=[canon(*t) for t in all_facts(r["cand"], r["seeds"])]
    res.append(dict(id=r["id"], nZ=len(Z), hops=r["hops"], nE=len(E), nA=len(A),
                    rr_shown=len(Z & set(E))/len(Z), rr_all=len(Z & set(A))/len(Z),
                    hit_shown=bool(Z & set(E)), hit_all=bool(Z & set(A)), any_fact=len(E)>0))
print("reachable and mapped:", len(res))
for key in ["rr_shown","rr_all","hit_shown","hit_all","any_fact"]:
    print(key, round(float(np.mean([r[key] for r in res])),3))
by=collections.defaultdict(list)
for r in res: by[r["hops"]].append(r)
for h,v in sorted(by.items()):
    print("hops",h,"n",len(v),"RR shown",round(float(np.mean([r['rr_shown'] for r in v])),3),"RR all",round(float(np.mean([r['rr_all'] for r in v])),3),"hit shown",round(float(np.mean([r['hit_shown'] for r in v])),3))
json.dump(res, open("od_retrieval_res.json","w"))
