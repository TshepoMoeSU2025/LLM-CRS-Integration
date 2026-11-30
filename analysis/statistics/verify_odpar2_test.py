import json,re,html,unicodedata,collections,numpy as np
from scipy.stats import wilcoxon
A='inputs/attachments/'
F={'A':A+'odpar2_qwen25-7b-instruct_test_fresh_promptA.jsonl','C':A+'odpar2_qwen25-7b-instruct_test_fresh_promptC.jsonl'}
ENT='inputs/opendialkg/opendialkg_entities.txt'
def fold(t):
    t=unicodedata.normalize("NFKD",html.unescape(str(t))); return "".join(c for c in t if not unicodedata.combining(c)).lower()
def norm(t):
    t=fold(t); t=re.sub(r"\s*\([^)]*\)\s*$","",t); t=re.sub(r"[^a-z0-9 ]"," ",t.replace("&"," and ")); t=re.sub(r"\s+"," ",t).strip()
    t=re.sub(r"^(?:the|a|an) (?=\S)","",t); t=re.sub(r"(?<=\S) (?:a f c|f c|afc|fc)$","",t); return t
def ntext(t):
    t=re.sub(r"[^a-z0-9 ]"," ",fold(t).replace("&"," and ")); return " "+re.sub(r"\s+"," ",t).strip()+" "
load=lambda p:[json.loads(l) for l in open(p) if l.strip()]
fr=load('inputs/opendialkg_test_fresh_500.jsonl'); byid={x['instance_id']:x for x in fr}
ids=list(byid)
# disjointness
for f in ('opendialkg_sample_500.jsonl','opendialkg_val_100.jsonl','opendialkg_val_200.jsonl'):
    o={x['instance_id'] for x in load('inputs/'+f)}; print('overlap with',f,len(o&set(ids)))
# also dialogue-level overlap (same conversation)? check id prefix
print('example ids',ids[:3])
KG={norm(l.rstrip("\n")) for l in open(ENT,encoding='utf-8')}
tgt={i:norm(byid[i]['ground_truth_items'][0]) for i in ids}
print('n',len(ids),'targets in KG',sum(t in KG for t in tgt.values()))
res={p:{r['instance_id']:r for r in load(F[p])} for p in F}
for p in res: assert set(res[p])==set(ids),p; print(p,{r['stage'] for r in res[p].values()},{r['prompt'] for r in res[p].values()},{r['model'] for r in res[p].values()})
def base(i,key):
    tn=ntext(re.sub(r"(?:INITIATOR/SEEKER|RESPONDENT/RECOMMENDER):"," ",byid[i]['dialogue_history'])); out,seen=[],set()
    for e in byid[i][key]:
        n=norm(e)
        if n and n not in seen:
            seen.add(n)
            if (" "+n+" ") not in tn: out.append(n)
    return out
S={'globalpop':{i:base(i,'global_pop100') for i in ids},'pop':{i:base(i,'pool50_by_popularity') for i in ids},'pool':{i:base(i,'pool50') for i in ids},
   'A raw':{i:res['A'][i]['ranked_raw'][:20] for i in ids},'A gr':{i:res['A'][i]['ranked_names'] for i in ids},'C raw40':{i:res['C'][i]['ranked_raw'] for i in ids},'C gr':{i:res['C'][i]['ranked_names'] for i in ids}}
def rrf(a,b,al=0.4,k0=60):
    pa={n:j for j,n in enumerate(a)};pb={n:j for j,n in enumerate(b)}
    return sorted(set(pa)|set(pb),key=lambda n:(-((al/(k0+pa[n]+1) if n in pa else 0)+((1-al)/(k0+pb[n]+1) if n in pb else 0)),pb.get(n,10**6)))
S['rrf']={i:rrf(S['C gr'][i],S['pool'][i]) for i in ids}
rec=lambda l,t,k:float(t in l[:k]); mrr=lambda l,t:1/(l.index(t)+1) if t in l[:20] else 0.
per={}
print('%-10s'%'','R@1 R@5 R@10 R@20 MRR')
for n,L in S.items():
    per[n]={k:np.array([rec(L[i],tgt[i],k) for i in ids]) for k in (1,5,10,20)}; per[n]['mrr']=np.array([mrr(L[i],tgt[i]) for i in ids])
    print('%-10s'%n,*[f'{per[n][k].mean():.4f}' for k in (1,5,10,20)],f"{per[n]['mrr'].mean():.4f}",'hits@10',int(per[n][10].sum()))
bad=0
for i in ids:
    g=res['C'][i]['ranked_names']; tn=ntext(re.sub(r"(?:INITIATOR/SEEKER|RESPONDENT/RECOMMENDER):"," ",byid[i]['dialogue_history']))
    if any(n not in KG or (" "+n+" ") in tn for n in g) or len(g)>20 or len(set(g))!=len(g): bad+=1
print('C grounded violating',bad,'empty',sum(len(res['C'][i]['ranked_names'])==0 for i in ids),'mean len',np.mean([len(res['C'][i]['ranked_names']) for i in ids]))
print('A empty',sum(len(res['A'][i]['ranked_names'])==0 for i in ids),'mean len A gr',np.mean([len(res['A'][i]['ranked_names']) for i in ids]))
for p in 'AC':
    r=[res[p][i] for i in ids]; print(p,'in KG',round(sum(x['n_in_kg'] for x in r)/sum(x['n_raw'] for x in r),3),'tokens',np.mean([x['gen_tokens'] for x in r]),'s/inst',np.mean([x['latency_ms_est'] for x in r])/1000,'peak',max(x['peak_alloc_gb'] for x in r))
rng=np.random.default_rng(0)
def paired(a,b):
    d=a-b; bt=[rng.choice(d,len(d)).mean() for _ in range(10000)]
    try: pv=wilcoxon(a,b).pvalue if np.any(d) else 1.
    except ValueError: pv=1.
    return round(float(d.mean()),4),round(float(np.percentile(bt,2.5)),4),round(float(np.percentile(bt,97.5)),4),float(round(pv,4)),int((d>0).sum()),int((d<0).sum())
for a,b in [('C gr','pop'),('C gr','A raw'),('C gr','A gr'),('C gr','pool'),('rrf','pop'),('rrf','pool'),('A gr','pop'),('A raw','pop')]:
    for k in (5,10,'mrr'): print(a,'-',b,k,paired(per[a][k],per[b][k]))
pool=np.array([tgt[i] in set(base(i,'pool50')) or tgt[i] in {norm(e) for e in byid[i]['pool50']} for i in ids]); print('pool cov',pool.mean())
h=per['C gr'][20]; print('C hits@20',int(h.sum()),'outside pool',int(h[~pool].sum()),'inside',int(h[pool].sum()))
h10=per['C gr'][10]; print('C hits@10',int(h10.sum()),'outside pool',int(h10[~pool].sum()))
# by type
print('by type R@10: C gr | C raw40 | A gr | A raw | pop | pool | rrf')
for t,n in collections.Counter(byid[i]['target_type'] for i in ids).most_common():
    m=np.array([byid[i]['target_type']==t for i in ids])
    if n>=25: print(f'{t:8s} n={n:3d}',*[f'{per[s][10][m].mean():.3f}' for s in ('C gr','C raw40','A gr','A raw','pop','pool','rrf')])
# overlap hits@10 between C gr and pop
c=per['C gr'][10]; p=per['pop'][10]; print('C&pop',int((c*p).sum()),'C only',int((c>p).sum()),'pop only',int((p>c).sum()))
# dev->test consistency: dev C gr R@10 .195 vs test .146 ; dev vs test A
print('test A gr R@10',per['A gr'][10].mean())
# Holm over three primary
ps=[paired(per['C gr'][k],per['pop'][k])[3] for k in (5,10,'mrr')]; print('p',ps)
# RRF components
print('rrf by type R@5')
print('---- extra: R@1 and by-type R@5 for fusion (descriptive)')
for a,b in [('rrf','pool'),('rrf','pop'),('C gr','pop')]: print(a,'-',b,'R@1',paired(per[a][1],per[b][1]))
print('rrf R@1 hits',int(per['rrf'][1].sum()),'pool',int(per['pool'][1].sum()),'pop',int(per['pop'][1].sum()),'C gr',int(per['C gr'][1].sum()))
