"""Direction test of Fig. 4(b) with a dataset-level bootstrap -> results/direction_test.json"""
import os, glob, pickle, json, numpy as np
from method import share, fuse
BASE = os.environ.get('RESULTS_DIR', 'results')
names = ['state-only EJE', 'target-embedded EJE', 'VAR-Granger', 'TE-EJE']
per_ds = {n: [] for n in names}           # list (one entry per dataset) of arrays of correctness values
for p in sorted(glob.glob(BASE + '/cache/Coupled__*/*.pkl')):
    r = pickle.load(open(p, 'rb'))
    if r.get('skip'):
        continue
    L = r['L']; sc = r['scores']; n = len(sc['TE']); D = L.shape[0]
    pairs = [(i, j) for i in range(D) for j in range(D) if i != j and L[i, j] == 1 and L[j, i] == 0]
    vals = {k: [] for k in names}
    for k in range(n):
        Ms = {'state-only EJE': share(sc['EJE_state'][k]), 'target-embedded EJE': share(sc['TE'][k]),
              'VAR-Granger': share(sc['VAR-Granger'][k]), 'TE-EJE': fuse(sc['TE'][k], sc['WALD'][k])}
        for nm, S in Ms.items():
            for i, j in pairs:
                v = np.log((S[i, j] + 1e-9) / (S[j, i] + 1e-9))
                vals[nm].append(1.0 if v > 0 else (0.5 if v == 0 else 0.0))
    for nm in names:
        per_ds[nm].append(np.array(vals[nm]))
rng = np.random.default_rng(0)
out = {}
nds = len(per_ds[names[0]])
for nm in names:
    arrs = per_ds[nm]
    sums = np.array([a.sum() for a in arrs]); cnts = np.array([len(a) for a in arrs])
    acc = sums.sum() / cnts.sum()
    bs = []
    for _ in range(2000):
        idx = rng.integers(0, nds, nds)
        bs.append(sums[idx].sum() / cnts[idx].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out[nm] = dict(acc=float(acc), lo=float(lo), hi=float(hi), n_cases=int(cnts.sum()), n_datasets=int(nds))
    print('%-22s acc %.3f  CI [%.3f, %.3f]  cases %d  datasets %d' % (nm, acc, lo, hi, cnts.sum(), nds))
json.dump(out, open(os.path.join(BASE, 'direction_test.json'), 'w'), indent=1)
