#!/usr/bin/env python
"""Reproduces Tables 4.25-4.28 of the thesis (Section 4.8) from the outputs of Grounding_Measures_KAGGLE.ipynb.
Usage: python grounding_analysis.py DIR   (DIR holds grounding_replies.jsonl, grounding_preference.jsonl, grounding_faithfulness.jsonl and grounding_inputs.json)
Seeds are fixed (bootstrap: 5,000 resamples). Pure numpy/scipy; no model is called."""
import json, sys, re, collections
import numpy as np
from scipy import stats
D = sys.argv[1].rstrip("/") + "/"
rd = lambda p: [json.loads(l) for l in open(D + p, encoding="utf-8") if l.strip()]
P, F = rd("grounding_preference.jsonl"), rd("grounding_faithfulness.jsonl")
I = json.load(open(D + "grounding_inputs.json"))
B = 5000

# ---------------------------------------------------------------- preference consistency (Tables 4.27, 4.28)
lab = {(r["ds"], r["instance_id"], r["item"]): r["label"] for r in P}
ids = {ds: sorted({r["instance_id"] for r in P if r["ds"] == ds}) for ds in ("redial", "opendialkg")}
byid = {ds: {r["instance_id"]: r for r in I[ds]} for ds in I}
SYS = {"redial": ["gemma_memory", "gemma_conv", "gemma_facts", "qwen_memory", "qwen_conv", "qwen_facts", "kbrd", "gold", "random_pool"],
       "opendialkg": ["gemma_memory", "gemma_rag", "qwen_memory", "qwen_rag", "kbrd_style", "gold", "random_pool"]}
L = {}
print("== Table 4.27 ==")
for ds in SYS:
    for s in SYS[ds]:
        d = {}
        for iid in ids[ds]:
            it = byid[ds][iid]["items"].get(s)
            if it is not None and (ds, iid, it) in lab: d[iid] = lab[(ds, iid, it)]
        L[(ds, s)] = d; n = len(d); c = collections.Counter(d.values())
        print(f"{ds:11s} {s:12s} n={n} ALIGNED {100*c['ALIGNED']/n:.1f}  NEUTRAL {100*c['NEUTRAL']/n:.1f}  CONTRADICTS {100*c['CONTRADICTS']/n:.1f}  PC {100-100*c['CONTRADICTS']/n:.1f}")
def mcnemar(ds, a, b, target="CONTRADICTS", seed=1):
    A, Bb = L[(ds, a)], L[(ds, b)]; common = sorted(set(A) & set(Bb))
    x = np.array([A[i] == target for i in common]); y = np.array([Bb[i] == target for i in common])
    b01, c01 = int((x & ~y).sum()), int((~x & y).sum()); p = stats.binomtest(b01, b01 + c01, .5).pvalue if b01 + c01 else 1.0
    d = x.astype(float) - y.astype(float); rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return len(common), 100 * x.mean(), 100 * y.mean(), 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), b01 + c01, p
print("== Table 4.28 (CONTRADICTS) ==")
for ds, a, b in [("redial","gemma_memory","gemma_conv"),("redial","qwen_memory","qwen_conv"),("redial","gemma_memory","gemma_facts"),("redial","qwen_memory","qwen_facts"),
                 ("redial","gemma_memory","kbrd"),("redial","qwen_memory","kbrd"),("redial","gemma_memory","gold"),("redial","gold","random_pool"),
                 ("opendialkg","gemma_memory","gemma_rag"),("opendialkg","qwen_memory","qwen_rag"),("opendialkg","gemma_memory","kbrd_style"),("opendialkg","qwen_memory","kbrd_style"),
                 ("opendialkg","gemma_memory","gold"),("opendialkg","gold","random_pool")]:
    print(ds, a, "vs", b, "| n=%d  %.1f vs %.1f  diff %+.1f (%+.1f to %+.1f)  discordant %d  p=%.3g" % mcnemar(ds, a, b))
pp = [mcnemar("redial","gemma_memory","gemma_conv")[-1], mcnemar("redial","qwen_memory","qwen_conv")[-1]]
o = sorted(range(2), key=lambda i: pp[i]); holm = [None, None]; run = 0
for r, i in enumerate(o): run = max(run, min(1, pp[i] * (2 - r))); holm[i] = run
print("Holm-adjusted p for the two pre-specified comparisons:", [round(h, 3) for h in holm])
print("== ALIGNED comparisons ==")
for ds, a, b in [("redial","gemma_memory","gemma_conv"),("redial","qwen_memory","qwen_conv"),("opendialkg","qwen_memory","qwen_rag")]:
    print("ALIGNED", ds, a, "vs", b, "| n=%d  %.1f vs %.1f  diff %+.1f (%+.1f to %+.1f)  discordant %d  p=%.3g" % mcnemar(ds, a, b, "ALIGNED"))

# ---------------------------------------------------------------- evidence faithfulness (Tables 4.25, 4.26)
def get(cond): return {r["instance_id"]: r for r in F if r["cond"] == cond}
rng = np.random.default_rng(7)
print("== Table 4.25 ==")
for c in ["gemma|plain","gemma|evidence","qwen|plain","qwen|evidence","gemma|mismatched-evidence control","qwen|mismatched-evidence control"]:
    rows = list(get(c).values()); ok = [r for r in rows if r["claims"]]
    n = np.array([len(r["claims"]) for r in ok]); s = np.array([sum(x["supported"] for x in r["claims"]) for r in ok])
    bs = [s[ix].sum() / n[ix].sum() for ix in (rng.integers(0, len(n), len(n)) for _ in range(B))]
    print(f"{c:36s} replies {len(rows)}  with a claim {len(ok)}  claims/reply {n.mean():.2f}  claim-level {s.sum()/n.sum():.3f} ({np.percentile(bs,2.5):.3f} to {np.percentile(bs,97.5):.3f})  reply-level {np.mean(s/n):.3f}  fully supported {100*np.mean(s==n):.1f}%  (claims {n.sum()}, supported {s.sum()})")

STOP = set("""You I He She They It We The A An This That These Those In On At For Of And But Or If As Since While When Both His Her Their Its My Your Our One Some Any All Also Have Has Had Is Are Was Were Be Been
Do Does Did Not No Yes What Who Which Where How Why There Here Then Than With From By To Like Love Enjoy Maybe Perhaps Consider Check Try Great Good Well Oh Sure Definitely Absolutely Actually Another Other
Many Most More Such Same Whose Speaking Thinking Looking Talking Based Given Considering TV British American Chinese English French Italian German Spanish Japanese Canadian Australian Irish""".split())
def names(txt):
    txt = re.sub(r"[\"“”]", " ", txt); toks = re.findall(r"[A-Za-z][A-Za-z\.\-&']*", txt); out, cur = [], []
    for t in toks:
        t = re.split(r"['’]", t)[0].rstrip(".") if not re.match(r"^([A-Z]\.){2,}", t) else t.rstrip(".")
        if t and t[0].isupper() and t not in STOP: cur.append(t)
        else:
            if cur: out.append(" ".join(cur)); cur = []
    if cur: out.append(" ".join(cur))
    return out
ctx = {r["instance_id"]: r for r in I["opendialkg"]}
def unsupported_names(r):
    ev = (" ".join(r["facts"]) + " " + r["item"] + " " + " ".join(ctx[r["instance_id"]]["context"])).lower()
    def has(w): w = w.lower(); return w in ev or (w.endswith("s") and w[:-1] in ev)
    return [nm for nm in names(r["reply"]) if not has(nm) and not all(has(w) for w in nm.split())]
print("== Table 4.26 ==")
NC = {}
for c in ["gemma|plain","gemma|evidence","qwen|plain","qwen|evidence"]:
    NC[c] = {i: not unsupported_names(r) for i, r in get(c).items()}
    print(f"name check {c:15s} every name found in {100*np.mean(list(NC[c].values())):.0f}% of {len(NC[c])} replies")
for bb in ("gemma", "qwen"):
    Pl, Ev = get(f"{bb}|plain"), get(f"{bb}|evidence")
    common = [i for i in Ev if i in Pl and Pl[i]["claims"] and Ev[i]["claims"]]
    sp = np.array([np.mean([c["supported"] for c in Pl[i]["claims"]]) for i in common]); se = np.array([np.mean([c["supported"] for c in Ev[i]["claims"]]) for i in common]); d = se - sp
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    b_ = int(((se == 1) & (sp < 1)).sum()); c_ = int(((sp == 1) & (se < 1)).sum())
    ids_ = [i for i in Ev if i in Pl]; nb = sum(1 for i in ids_ if NC[f"{bb}|evidence"][i] and not NC[f"{bb}|plain"][i]); nc = sum(1 for i in ids_ if NC[f"{bb}|plain"][i] and not NC[f"{bb}|evidence"][i])
    print(f"{bb}: pairs {len(common)}  diff {d.mean():+.3f} ({np.percentile(bs,2.5):+.3f} to {np.percentile(bs,97.5):+.3f})  Wilcoxon p={stats.wilcoxon(d[d!=0]).pvalue:.2g}  fully supported evidence-only/plain-only {b_}/{c_} p={stats.binomtest(b_,b_+c_,.5).pvalue:.2g}  name check {nb}/{nc} p={stats.binomtest(nb,nb+nc,.5).pvalue:.2g}")
rl = lambda c: [np.mean([x["supported"] for x in r["claims"]]) for r in get(c).values() if r["claims"]]
print("Mann-Whitney Gemma vs Qwen: with evidence p=%.4g  without p=%.3g" % (stats.mannwhitneyu(rl("gemma|evidence"), rl("qwen|evidence")).pvalue, stats.mannwhitneyu(rl("gemma|plain"), rl("qwen|plain")).pvalue))
for c in ["gemma|plain","gemma|evidence","qwen|plain","qwen|evidence"]:
    a = [(all(x["supported"] for x in r["claims"])) == NC[c][i] for i, r in get(c).items() if r["claims"]]
    print(f"agreement of 'fully supported' with 'every name found', {c}: {100*np.mean(a):.0f}% of {len(a)}")
for bb in ("gemma", "qwen"):
    gen, rel = [], []
    for i, r in get(f"{bb}|evidence").items():
        if not r["claims"]: continue
        s = np.mean([x["supported"] for x in r["claims"]])
        (gen if all(re.search(r"--(is-a|Gender)-->", f) for f in r["facts"]) else rel).append(s)
    print(f"{bb} with evidence: type-only items (every fact is 'is-a' or 'Gender') n={len(gen)} mean {np.mean(gen):.2f}; other items n={len(rel)} mean {np.mean(rel):.2f}")
