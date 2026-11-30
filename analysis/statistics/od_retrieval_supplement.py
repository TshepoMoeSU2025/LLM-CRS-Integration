import json,re,collections
import numpy as np
src=open("od_retrieval.py").read()
exec(src.split("rows=[]; map_ok=0")[0])   # loads data, FACTS, helpers
rows=json.load(open("od_retrieval_rows.json"))
fresh_by={x["instance_id"]:x for x in fresh}
sh=[];rel_match=[];pool_sizes=[];target_rank_rel=[]
for r in rows:
    if not r["reachable"] or not r["mapped"]: continue
    x=fresh_by[r["id"]]; pool=x["pool50"][:50]; seeds=r["seeds"]
    gold_rel=canon(*r["gold"][-1])[1]
    has=0; same=0; n=0
    for c in pool:
        if norm(c)==norm(r["cand"]): continue
        n+=1
        f=shown_facts(c,seeds)
        if f: has+=1
        if any(canon(*t)[1]==gold_rel for t in f): same+=1
    pool_sizes.append(n+1); sh.append(has/max(n,1)); rel_match.append(same)
print("instances",len(sh))
print("mean pool size",round(np.mean(pool_sizes),1))
print("distractors with >=1 shown fact (mean share)",round(float(np.mean(sh)),3))
print("distractors whose shown facts carry the SAME relation as the gold edge: mean count",round(float(np.mean(rel_match)),1),"median",float(np.median(rel_match)), "share of instances with zero such distractors", round(float(np.mean([m==0 for m in rel_match])),3))
