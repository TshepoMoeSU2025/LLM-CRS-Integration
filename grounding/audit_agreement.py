"""Agreement of the author with the verifier on the three audit samples.
Usage: python3 audit_agreement.py filled.xlsx key.xlsx   (the key stays private)
Cohen's kappa, percentile bootstrap (5,000 resamples, seed 2026) and Clopper-Pearson intervals."""
import sys, collections
import numpy as np, openpyxl
from scipy.stats import beta

def cp(x, n, a=0.05):
    lo = 0.0 if x == 0 else beta.ppf(a / 2, x, n - x + 1)
    hi = 1.0 if x == n else beta.ppf(1 - a / 2, x + 1, n - x)
    return lo, hi

def kappa(a, b, cats):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((sum(x == c for x in a) / n) * (sum(y == c for y in b) / n) for c in cats)
    return po, ((po - pe) / (1 - pe) if pe < 1 else float('nan'))

def boot(a, b, cats, B=5000, seed=2026):
    rng = np.random.default_rng(seed); n = len(a); a = np.array(a); b = np.array(b); ks = []; ps = []
    for _ in range(B):
        i = rng.integers(0, n, n); po, k = kappa(list(a[i]), list(b[i]), cats); ps.append(po)
        if not np.isnan(k): ks.append(k)
    return np.percentile(ps, [2.5, 97.5]), np.percentile(ks, [2.5, 97.5])

def load(filled, keyf):
    f = openpyxl.load_workbook(filled); k = openpyxl.load_workbook(keyf)['Key']
    key = {(k.cell(r, 1).value, k.cell(r, 2).value): (str(k.cell(r, 3).value).strip().upper(), k.cell(r, 5).value)
           for r in range(2, k.max_row + 1)}
    cols = {'Faithfulness': 5, 'Preference': 4, 'Contradicts_sample': 6}
    out = {}
    for name, c in cols.items():
        ws = f[name]; rows = []
        for r in range(2, ws.max_row + 1):
            i = ws.cell(r, 1).value; h = ws.cell(r, c).value
            rows.append(dict(id=i, human=None if h is None else str(h).strip().upper(), key=key[(name, i)][0],
                             cond=key[(name, i)][1], ds=ws.cell(r, 2).value if name == 'Contradicts_sample' else None))
        out[name] = rows
    return out

if __name__ == '__main__':
    d = load(sys.argv[1], sys.argv[2])
    F = d['Faithfulness']; yn = [r for r in F if r['human'] in ('Y', 'N')]
    a = [r['human'] for r in yn]; b = [r['key'] for r in yn]; po, k = kappa(a, b, ['Y', 'N']); cpo, ck = boot(a, b, ['Y', 'N'])
    print('FAITHFULNESS n=%d of %d (author Y/N)  agree %.3f [%.3f, %.3f]  kappa %.2f [%.2f, %.2f]' % (len(yn), len(F), po, *cpo, k, *ck))
    print('  author counts', collections.Counter(r['human'] for r in F))
    for lab in 'YN':
        s = [r for r in yn if r['key'] == lab]; print('  verifier', lab, len(s), 'confirmed', sum(r['human'] == lab for r in s))
    print('  no-claims items by verifier verdict', collections.Counter(r['key'] for r in F if r['human'] == 'NO CLAIMS'))
    P = d['Preference']; cats = ['ALIGNED', 'NEUTRAL', 'CONTRADICTS']
    a = [r['human'] for r in P]; b = [r['key'] for r in P]; po, k = kappa(a, b, cats); cpo, ck = boot(a, b, cats)
    print('PREFERENCE n=%d agree %.3f [%.3f, %.3f] kappa %.2f [%.2f, %.2f]' % (len(P), po, *cpo, k, *ck))
    print('  author counts', collections.Counter(a))
    for lab in cats:
        s = [r for r in P if r['key'] == lab]; x = sum(r['human'] == lab for r in s); print('  verifier', lab, len(s), 'confirmed', x, 'CP', [round(v, 3) for v in cp(x, len(s))])
    for ds in ('redial', 'opendialkg'):
        s = [r for r in P if r['cond'] == ds]; print('  ', ds, len(s), 'agree', sum(r['human'] == r['key'] for r in s), collections.Counter(r['human'] for r in s))
    C = d['Contradicts_sample']
    print('CONTRADICTS READING n=%d' % len(C), collections.Counter(r['human'] for r in C))
    for ds in ('ReDial', 'OpenDialKG'):
        s = [r for r in C if r['ds'] == ds]; print('  ', ds, len(s), collections.Counter(r['human'] for r in s))
    x = sum(r['human'] == 'CLEAR CONFLICT' for r in C); print('  clear conflicts', x, 'of', len(C), 'CP', [round(v, 4) for v in cp(x, len(C))])
    x = sum(r['human'] == 'CONTRADICTS' for r in P if r['key'] == 'CONTRADICTS'); print('  verifier contradicts confirmed in preference sheet', x, 'of 20', [round(v, 3) for v in cp(x, 20)])
