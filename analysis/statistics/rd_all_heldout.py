#!/usr/bin/env python3
"""All six held-out per-candidate runs (Qwen, Gemma x facts, memory, conv): vs KBRD, Holm, arm and backbone contrasts, alpha sensitivity. Run with python3 -I."""
import json, glob, math, numpy as np
D="inputs/hpc_rdgemma/data"; H1="inputs/heldout_done"; H2="inputs/gemma_arms_done"
load=lambda p:[json.loads(l) for l in open(p,encoding="utf-8") if l.strip()]
QWF=load(f"{D}/rag_scored_batched_qwen25-7b-instruct_clean_pool50_reachable_candidate_info_heldout.jsonl"); order=[r["instance_id"] for r in QWF]
kb={r["instance_id"]:[str(x) for x in r["ranked_items"]] for r in load(f"{D}/kbrd_predictions_turnlevel_filtered.jsonl")}
gt={r["instance_id"]:set(map(str,r["ground_truth_items"])) for r in load(f"{D}/eval_instances_turnlevel_FROZEN_v1.jsonl")}
def merge(g,n):
    d={}
    for f in sorted(glob.glob(g)):
        for r in load(f):
            assert r["instance_id"] not in d; d[r["instance_id"]]=r
    assert set(d)==set(order) and len(d)==n,(len(d)); 
    for i in order: assert set(c["candidate_id"] for c in json.loads(d[i]["response"]))==set(kb[i])
    return d
R={"Qwen facts":{r["instance_id"]:r for r in QWF},
   "Qwen memory":merge(f"{H1}/rdarm_qwen_memory_s*/*.jsonl",450),"Qwen conv":merge(f"{H1}/rdarm_qwen_conv_s*/*.jsonl",450),
   "Gemma facts":merge(f"{H1}/rdrr_gemma_s*/*.jsonl",450),"Gemma memory":merge(f"{H2}/rdarm_gemma_memory_s*/*.jsonl",450),"Gemma conv":merge(f"{H2}/rdarm_gemma_conv_s*/*.jsonl",450)}
def metrics(rank,g):
    o={}
    for k in (1,5,10,20): o[f"R@{k}"]=len(set(rank[:k])&g)/len(g)
    rr=[1/(j+1) for j,m in enumerate(rank) if m in g]; o["MRR"]=rr[0] if rr else 0.0
    dcg=sum(1/math.log2(j+2) for j,m in enumerate(rank[:10]) if m in g); idcg=sum(1/math.log2(j+2) for j in range(min(len(g),10))); o["NDCG@10"]=dcg/idcg
    return o
def blend(l,k_,a=0.4,k=60):
    sl={m:1/(k+j+1) for j,m in enumerate(l)}; sk={m:1/(k+j+1) for j,m in enumerate(k_)}; pos={m:j for j,m in enumerate(k_)}
    return sorted(k_,key=lambda m:(-(a*sl[m]+(1-a)*sk[m]),pos[m]))
rk=lambda d,i:[str(x) for x in d[i]["ranked_items"]]
M={"KBRD":[metrics(kb[i],gt[i]) for i in order]}
for n,d in R.items():
    M[n+" LLM"]=[metrics(rk(d,i),gt[i]) for i in order]; M[n+" Blend"]=[metrics(blend(rk(d,i),kb[i]),gt[i]) for i in order]
N=len(order); rng=np.random.default_rng(1); idx=rng.integers(0,N,size=(20000,N)); B=200000
def test(a,b,k):
    d=np.array([x[k]-y[k] for x,y in zip(M[a],M[b])]); bs=d[idx].mean(1); lo,hi=np.percentile(bs,[2.5,97.5])
    # exact-ish sign-flip p with B flips, in chunks
    obs=abs(d.mean())-1e-12; c=0
    for _ in range(B//20000):
        s=rng.choice([-1,1],size=(20000,N)); c+=(np.abs((s*d).mean(1))>=obs).sum()
    p=(c+1)/(B+1); return d.mean(),lo,hi,p
def holm(ps):
    o=sorted(range(len(ps)),key=lambda i:ps[i]); adj=[0]*len(ps); run=0
    for r,i in enumerate(o): run=max(run,(len(ps)-r)*ps[i]); adj[i]=min(1,run)
    return adj
fam=("R@5","R@10","MRR"); allp=[]; rows=[]
for n in R:
    for s in ("LLM","Blend"):
        res=[test(f"{n} {s}","KBRD",k) for k in fam]; adj=holm([r[3] for r in res])
        for k,r,a in zip(fam,res,adj): rows.append((n,s,k,r,a)); allp.append(r[3])
print("== vs KBRD, pre-specified-style family (R@5, R@10, MRR), Holm within run and system (3 tests); p from 200k sign flips")
for n,s,k,r,a in rows: print(f"{n:13}{s:6}{k:6} {r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}] p={r[3]:.4f} Holm(3)={a:.4f}")
# Blend family across the six runs x 3 metrics = 18 tests
bl=[(n,k,r) for n,s,k,r,a in rows if s=="Blend"]; adj18=holm([r[3] for _,_,r in bl])
print("\n== blend vs KBRD, Holm over all 18 blend tests (6 runs x R@5,R@10,MRR)")
for (n,k,r),a in zip(bl,adj18): print(f"{n:13}{k:6} p={r[3]:.4f} Holm(18)={a:.4f}")
print("\n== contrasts (paired, LLM alone and Blend)")
for suf in (" LLM"," Blend"):
    for a,b in [("Gemma memory","Gemma facts"),("Gemma conv","Gemma facts"),("Gemma memory","Gemma conv"),
                ("Gemma facts","Qwen facts"),("Gemma memory","Qwen memory"),("Gemma conv","Qwen conv")]:
        for k in fam:
            m,lo,hi,p=test(a+suf,b+suf,k); print(f"{a+suf:20}-{b+suf:19}{k:6} {m:+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.4f}")
print("\n== alpha sensitivity of blend (descriptive; alpha 0.4 was frozen before)")
for n in R:
    out=[]
    for a in (0.2,0.3,0.4,0.5,0.6):
        mm=[metrics(blend(rk(R[n],i),kb[i],a),gt[i]) for i in order]
        out.append(f"a={a}: R@5 {np.mean([x['R@5'] for x in mm]):.3f} R@10 {np.mean([x['R@10'] for x in mm]):.3f} MRR {np.mean([x['MRR'] for x in mm]):.3f}")
    print(n,"|"," | ".join(out))
print("\n== scored share / latency")
for n,d in R.items(): print(n,round(100*sum(d[i]["n_scored"] for i in order)/sum(d[i]["n_candidates"] for i in order),1),"% scored; mean s/inst",round(np.mean([d[i]["latency_ms"] for i in order])/1000,1))
# overlap: how many instances improved by Gemma blend vs KBRD at R@10 in both arms
