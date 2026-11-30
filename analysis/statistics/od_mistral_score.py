#!/usr/bin/env python3
"""Mistral vs Qwen vs Gemma OpenDialKG graph-facts reranker on the 317 reachable fresh instances (500-scale = x317/500)."""
import json, re, html, unicodedata, numpy as np, collections
from scipy.stats import wilcoxon
A = "inputs/attachments/"
F = {"Mistral": f"{A}/odrr_mistral-7b-instruct-v02_test_fresh_facts_pool50__1_.jsonl",
     "Qwen": f"{A}/odrr_qwen25-7b-instruct_test_fresh_facts_pool50__1_.jsonl",
     "Gemma": "inputs/odrr_gemma/odrr_gemma-2-9b-it_test_fresh_facts_pool50.jsonl"}
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def _fold(t):
    t = unicodedata.normalize("NFKD", html.unescape(str(t))); return "".join(c for c in t if not unicodedata.combining(c)).lower()
def norm(t):
    t = _fold(t); t = re.sub(r"\s*\([^)]*\)\s*$", "", t); t = re.sub(r"[^a-z0-9 ]", " ", t.replace("&", " and ")); t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(?:the|a|an) (?=\S)", "", t); t = re.sub(r"(?<=\S) (?:a f c|f c|afc|fc)$", "", t); return t
def norm_text(t): t = re.sub(r"[^a-z0-9 ]", " ", _fold(t).replace("&", " and ")); return " " + re.sub(r"\s+", " ", t).strip() + " "
def names_of(es):
    out, seen = [], set()
    for e in es:
        n = norm(e)
        if n and n not in seen: seen.add(n); out.append(n)
    return out
inst = {x["instance_id"]: x for x in load("inputs/opendialkg_test_fresh_500.jsonl")}
tgt = {i: norm(x["ground_truth_items"][0]) for i, x in inst.items()}
reach = [i for i, x in inst.items() if tgt[i] in set(names_of(x["pool50"][:50]))]
print("reachable:", len(reach))
R = {m: {r["instance_id"]: r for r in load(p)} for m, p in F.items()}
for m in R: print(m, "records", len(R[m]), "missing reachable:", sum(i not in R[m] for i in reach), "scored share %.3f" % (sum(R[m][i]["n_scored"] for i in reach)/sum(R[m][i]["n_candidates"] for i in reach)))
ids = [i for i in reach if all(i in R[m] for m in R)]
def base(i, key):
    tn = norm_text(re.sub(r"(?:INITIATOR/SEEKER|RESPONDENT/RECOMMENDER):", " ", inst[i]["dialogue_history"]))
    return [n for n in names_of(inst[i][key][:50]) if (" " + n + " ") not in tn]
S = {"Popularity in pool": {i: base(i, "pool50_by_popularity") for i in ids}, "Pool order": {i: base(i, "pool50") for i in ids}}
for m in R: S[f"Reranker {m}"] = {i: names_of(R[m][i]["ranked_names"]) for i in ids}
def rrf(a, b, al=.5, k0=60):
    pa = {n: j for j, n in enumerate(a)}; pb = {n: j for j, n in enumerate(b)}
    return sorted(set(pa) | set(pb), key=lambda n: (-((al/(k0+pa[n]+1) if n in pa else 0) + ((1-al)/(k0+pb[n]+1) if n in pb else 0)), pa.get(n, 10**6)))
for m in R: S[f"Pool order + {m} (RRF)"] = {i: rrf(S[f"Reranker {m}"][i], S["Pool order"][i]) for i in ids}
KS = (1, 5, 10, 20)
rec = lambda l, t, k: float(t in l[:k]); rr = lambda l, t: 1/(l.index(t)+1) if t in l[:20] else 0.0
nd = lambda l, t: 1/np.log2(l.index(t)+2) if t in l[:10] else 0.0
P = {s: {**{k: np.array([rec(L[i], tgt[i], k) for i in ids]) for k in KS}, "mrr": np.array([rr(L[i], tgt[i]) for i in ids]), "ndcg": np.array([nd(L[i], tgt[i]) for i in ids])} for s, L in S.items()}
sc = len(ids)/500
print(f"\nn={len(ids)} instances (500-scale factor {sc:.3f}).  Values: on the 317 | (500-scale)")
print(f"{'system':36}" + "".join(f"R@{k:<12}" for k in KS) + "MRR@20        NDCG@10")
for s in P: print(f"{s:36}" + "".join(f"{P[s][k].mean():.3f} ({P[s][k].mean()*sc:.3f}) " for k in KS) + f"{P[s]['mrr'].mean():.3f} ({P[s]['mrr'].mean()*sc:.3f}) {P[s]['ndcg'].mean():.3f} ({P[s]['ndcg'].mean()*sc:.3f})")
rng = np.random.default_rng(0)
def paired(a, b):
    d = a - b; bs = rng.choice(d, (10000, len(d))).mean(1)
    try: p = wilcoxon(a, b, zero_method="wilcox").pvalue if np.any(d) else 1.0
    except ValueError: p = 1.0
    return d.mean(), *np.percentile(bs, [2.5, 97.5]), p, int((d > 0).sum()), int((d < 0).sum())
def show(lab, s1, s2, keys=((1,"R@1"),(5,"R@5"),(10,"R@10"),(20,"R@20"),("mrr","MRR@20"))):
    print(f"\n{lab}")
    for k, n in keys:
        d, lo, hi, p, b, w = paired(P[s1][k], P[s2][k]); print(f"  {n:8} {d:+.3f} [{lo:+.3f},{hi:+.3f}]  500-scale {d*sc:+.3f}  p={p:.4f}  {b}/{w}")
for m in R:
    print(f"\n=== {m} reranker minus popularity in pool (pre-specified: R@5, R@10, MRR@20; Holm over 3) ===")
    rows = [(n, *paired(P[f'Reranker {m}'][k], P['Popularity in pool'][k])) for k, n in ((5, "R@5"), (10, "R@10"), ("mrr", "MRR@20"))]
    o = np.argsort([r[4] for r in rows]); holm = [0]*3; run = 0
    for rank, j in enumerate(o): run = max(run, min(1, rows[j][4]*(3-rank))); holm[j] = run
    for r, h in zip(rows, holm): print(f"  {r[0]:8} {r[1]:+.3f} [{r[2]:+.3f},{r[3]:+.3f}]  500-scale {r[1]*sc:+.3f}  p={r[4]:.4f} Holm={h:.4f}  {r[5]}/{r[6]}")
    show(f"{m} reranker minus pool order (descriptive)", f"Reranker {m}", "Pool order")
show("Mistral minus Qwen reranker", "Reranker Mistral", "Reranker Qwen"); show("Mistral minus Gemma reranker", "Reranker Mistral", "Reranker Gemma"); show("Gemma minus Qwen reranker (check vs Table 4.33)", "Reranker Gemma", "Reranker Qwen")
show("Pool order + Mistral (RRF) minus popularity (exploratory)", "Pool order + Mistral (RRF)", "Popularity in pool", ((5,"R@5"),(10,"R@10"),("mrr","MRR@20")))
# top-ten in common
top10 = {m: {i for j, i in enumerate(ids) if P[f"Reranker {m}"][10][j]} for m in R}
print("\ntop-10 hits:", {m: len(v) for m, v in top10.items()}, "| Mistral&Qwen", len(top10["Mistral"] & top10["Qwen"]), "Mistral&Gemma", len(top10["Mistral"] & top10["Gemma"]), "all three", len(top10["Mistral"] & top10["Qwen"] & top10["Gemma"]))
# by type
print("\nRecall@10 by type (317 instances), n>=25:")
types = collections.Counter(inst[i]["target_type"] for i in ids)
print(f"{'type':8}{'n':>4}" + "".join(f"{m[:12]:>13}" for m in ["Reranker Mistral","Reranker Qwen","Reranker Gemma","Popularity in pool","Pool order"]))
for ty, c in types.most_common():
    if c < 25: continue
    sel = [j for j, i in enumerate(ids) if inst[i]["target_type"] == ty]
    print(f"{ty:8}{c:4d}" + "".join(f"{P[m][10][sel].mean():13.3f}" for m in ["Reranker Mistral","Reranker Qwen","Reranker Gemma","Popularity in pool","Pool order"]))
