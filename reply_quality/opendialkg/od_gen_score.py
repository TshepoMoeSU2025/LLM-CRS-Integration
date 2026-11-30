#!/usr/bin/env python3
"""BLEU, Distinct-n and token-F1 for the OpenDialKG response-generation runs (same code as the ReDial notebook 10_bleu_distinct).
Usage: python3 -I od_gen_score.py --dir DIR_WITH_odgen_*.jsonl   (files odgen_{qwen,gemma}_{memory,rag}.jsonl, possibly in sub-folders)"""
import json, glob, argparse, numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
from scipy.stats import wilcoxon
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--boot", type=int, default=10000); A = ap.parse_args()
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
smooth = SmoothingFunction().method1
R = {}
for f in sorted(glob.glob(f"{A.dir}/**/odgen_*.jsonl", recursive=True)):
    c = json.loads(open(f).readline())["condition"]; recs = load(f); ids = [r["instance_id"] for r in recs]
    assert len(ids) == len(set(ids)), f"duplicates in {f}"; R[c] = {r["instance_id"]: r for r in recs}
print({c: len(d) for c, d in R.items()})
tok = lambda s: word_tokenize(s.lower())
def per_instance(r):
    g, ref = tok(r["generated"]), [tok(r["reference"])]
    out = {}
    for n in (1, 2, 3, 4): out[f"BLEU@{n}"] = sentence_bleu(ref, g, weights=tuple(1.0 / n for _ in range(n)) + (0.0,) * (4 - n), smoothing_function=smooth)
    a, b = set(g), set(ref[0])
    p = len(a & b) / len(a) if a else 0.0; q = len(a & b) / len(b) if b else 0.0
    out["F1"] = 2 * p * q / (p + q) if p + q else 0.0
    return out
def distinct(recs):
    toks = [tok(r["generated"]) for r in recs if r["generated"]]; out = {}
    for n in (1, 2, 3, 4):
        grams = [tuple(t[i:i + n]) for t in toks for i in range(len(t) - n + 1)]
        out[f"Distinct-{n}"] = len(set(grams)) / len(grams) if grams else 0.0
    return out
def on_topic(r):                      # as in the ReDial notebook: the first word of the item name is still present in the text
    w = r["item"].split(" (")[0].strip().lower().split(); first = w[0] if w else ""
    return len(first) > 2 and first in r["generated"].lower()
P = {c: {i: per_instance(r) for i, r in d.items() if r["generated"] and r["reference"]} for c, d in R.items()}
keys = ["BLEU@1", "BLEU@2", "BLEU@3", "BLEU@4", "F1"]
def table(title, subset):
    print(f"\n{title}\n{'condition':14}{'n':>5} " + " ".join(f"{k:>8}" for k in keys) + "  " + " ".join(f"{'D-'+str(n):>7}" for n in (1, 2, 3, 4)) + "  mean words")
    for c in sorted(R):
        ids = [i for i in P[c] if subset(R[c][i])]
        d = distinct([R[c][i] for i in ids])
        print(f"{c:14}{len(ids):5d} " + " ".join(f"{np.mean([P[c][i][k] for i in ids]):8.4f}" for k in keys) + "  " + " ".join(f"{d[f'Distinct-{n}']:7.3f}" for n in (1, 2, 3, 4)) + f"  {np.mean([len(R[c][i]['generated'].split()) for i in ids]):.1f}")
table("All valid generations", lambda r: True)
table("On-topic generations (item name still present), as used for ReDial", on_topic)
print("\noff-topic share:", {c: round(1 - np.mean([on_topic(R[c][i]) for i in P[c]]), 3) for c in sorted(R)})
rng = np.random.default_rng(0)
print("\nMemory minus RAG within backbone (paired; all valid generations): mean difference [95% bootstrap CI], Wilcoxon p")
for m in ("qwen", "gemma"):
    a, b = f"{m}_memory", f"{m}_rag"
    if a in P and b in P:
        ids = sorted(set(P[a]) & set(P[b]))
        for k in ("BLEU@1", "BLEU@4", "F1"):
            d = np.array([P[a][i][k] - P[b][i][k] for i in ids]); bs = d[rng.integers(0, len(d), size=(A.boot, len(d)))].mean(1)
            try: p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            except ValueError: p = 1.0
            print(f"{m:6}{k:8} n={len(ids)} {d.mean():+.4f} [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] p={p:.3f}")
same = {m: np.mean([R[f'{m}_memory'][i]["item"] == R[f'{m}_rag'][i]["item"] for i in set(R[f'{m}_memory']) & set(R[f'{m}_rag'])]) for m in ("qwen", "gemma") if f"{m}_memory" in R and f"{m}_rag" in R}
print("share of instances where Memory and RAG verbalise the same item:", {k: round(v, 3) for k, v in same.items()})
print("mean latency s:", {c: round(np.mean([r['latency_s'] for r in d.values()]), 1) for c, d in R.items()})
