"""Extended tests of the two failure mechanisms (Tables S7, S15, S17 and S18).

  cancel    : mean percentile of the true edges by cancellation index, with all entries and with the
              off-diagonal entries only (noise-free Simple condition without a hidden variable,
              true edges from the corrected labels)
  direction : direction test with bootstrap intervals for TE-EJE, its nonlinear component with other
              target-delay settings (te_settings.py) and VAR-Granger
  settings  : joint AUROC per tier for every setting computed by te_settings.py
Output: results/mechanisms_extended.json
"""
import os, sys, glob, json, pickle, warnings
import numpy as np
from collections import defaultdict
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
from method import share, fuse
from aggregate import metrics, tier_of

BASE = os.environ.get('RESULTS_DIR', 'results')
SET = os.path.join(BASE, 'settings')
CANC = json.load(open(os.path.join(BASE, 'cancellation.json')))
rng = np.random.default_rng(0)
OUT = {}


def pct(S, mask=None):
    if mask is None:
        r = rankdata(S.ravel()).reshape(S.shape)
        return (r - 1) / (S.size - 1)
    v = S[mask]
    r = rankdata(v)
    P = np.full(S.shape, np.nan)
    P[mask] = (r - 1) / (len(v) - 1)
    return P


# sign cancellation
methods = {'TE-EJE': lambda sc, k: fuse(sc['TE'][k], sc['WALD'][k]), 'nonlinear component': lambda sc, k: sc['TE'][k],
           'S-map': lambda sc, k: sc['S-map'][k], 'VAR-Granger': lambda sc, k: sc['VAR-Granger'][k],
           'PCMCI+': lambda sc, k: sc['PCMCI+ (ParCorr)'][k], 'Gaussian FDT': lambda sc, k: sc['Gaussian FDT'][k],
           'VARLiNGAM': lambda sc, k: sc['VARLiNGAM'][k]}
E = []
for p in glob.glob(BASE + '/cache/Simple__sigma0/*.pkl'):
    r = pickle.load(open(p, 'rb'))
    if r.get('skip') or r['name'] not in CANC or r['Lc'] is None:
        continue
    kap = np.array(CANC[r['name']]['kappa'])
    en = np.array(CANC[r['name']]['energy'])
    Lc = r['Lc']
    if kap.shape != Lc.shape:
        continue
    sc = r['scores']
    n = len(sc['TE'])
    off = ~np.eye(3, dtype=bool)
    Pfull = {m: np.mean([pct(f(sc, k)) for k in range(n)], 0) for m, f in methods.items()}
    Poff = {m: np.mean([pct(f(sc, k), off) for k in range(n)], 0) for m, f in methods.items()}
    for i in range(3):
        for j in range(3):
            if Lc[i, j] == 1 and en[i, j] > 1e-12:
                E.append(dict(kappa=float(kap[i, j]), diag=(i == j), full={m: float(Pfull[m][i, j]) for m in methods},
                              off={m: (float(Poff[m][i, j]) if i != j else None) for m in methods}))
bins = [0, 0.05, 0.2, 0.5, 1.0001]


def binned(sel, key):
    o = {}
    for m in methods:
        o[m] = []
        for a, b in zip(bins[:-1], bins[1:]):
            v = [e[key][m] for e in sel if a <= e['kappa'] < b]
            o[m].append(dict(mean=float(np.mean(v)) if v else None, n=len(v)))
    return o


offE = [e for e in E if not e['diag']]
OUT['cancel'] = dict(all_edges_full=binned(E, 'full'), offdiag_edges_full=binned(offE, 'full'),
                     offdiag_edges_off=binned(offE, 'off'), n_all=len(E), n_off=len(offE),
                     diag_share_by_bin=[float(np.mean([e['diag'] for e in E if a <= e['kappa'] < b])) for a, b in zip(bins[:-1], bins[1:])])


# direction test
def correct(S, pairs):
    v = []
    for i, j in pairs:
        x = np.log((S[i, j] + 1e-9) / (S[j, i] + 1e-9))
        v.append(1.0 if x > 0 else (0.5 if x == 0 else 0.0))
    return v


settings = sorted(os.path.basename(d) for d in glob.glob(SET + '/*'))
per = defaultdict(list)
for p in sorted(glob.glob(BASE + '/cache/Coupled__*/*.pkl')):
    r = pickle.load(open(p, 'rb'))
    if r.get('skip'):
        continue
    L = r['L']
    sc = r['scores']
    n = len(sc['TE'])
    D = L.shape[0]
    pairs = [(i, j) for i in range(D) for j in range(D) if i != j and L[i, j] == 1 and L[j, i] == 0]
    cdir = os.path.basename(os.path.dirname(p))
    vals = defaultdict(list)
    for k in range(n):
        vals['energy, no delays'] += correct(share(sc['EJE_state'][k]), pairs)
        vals['energy, tau=8, m=2'] += correct(share(sc['TE'][k]), pairs)
        vals['VAR-Granger'] += correct(share(sc['VAR-Granger'][k]), pairs)
        vals['TE-EJE'] += correct(fuse(sc['TE'][k], sc['WALD'][k]), pairs)
    for s in settings:
        q = os.path.join(SET, s, cdir, os.path.basename(p))
        if os.path.exists(q):
            S = pickle.load(open(q, 'rb'))['S']
            for k in range(n):
                vals['energy ' + s] += correct(share(S[k]), pairs)
                vals['fused ' + s] += correct(fuse(S[k], sc['WALD'][k]), pairs)
    for nm, v in vals.items():
        per[nm].append(np.array(v))
D_out = {}
nds = len(per['TE-EJE'])
idx = [rng.integers(0, nds, nds) for _ in range(2000)]
for nm, arrs in per.items():
    if len(arrs) != nds:
        D_out[nm] = dict(acc=float(np.concatenate(arrs).mean()), n_datasets=len(arrs))
        continue
    s = np.array([a.sum() for a in arrs])
    c = np.array([len(a) for a in arrs])
    bs = [s[ix].sum() / c[ix].sum() for ix in idx]
    D_out[nm] = dict(acc=float(s.sum() / c.sum()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                     cases=int(c.sum()), n_datasets=nds)
sV = np.array([a.sum() for a in per['VAR-Granger']])
sT = np.array([a.sum() for a in per['TE-EJE']])
c = np.array([len(a) for a in per['TE-EJE']])
bs = [(sV[ix].sum() - sT[ix].sum()) / c[ix].sum() for ix in idx]
D_out['VAR-Granger minus TE-EJE'] = dict(diff=float((sV.sum() - sT.sum()) / c.sum()),
                                         lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
OUT['direction'] = D_out

# joint AUROC per tier for every setting
V = {}
for s in settings:
    acc = defaultdict(lambda: defaultdict(list))
    for q in glob.glob(SET + '/' + s + '/*/*.pkl'):
        rr = pickle.load(open(q, 'rb'))
        if rr.get('skip'):
            continue
        p = os.path.join(BASE, 'cache', os.path.basename(os.path.dirname(q)), os.path.basename(q))
        if not os.path.exists(p):
            continue
        r = pickle.load(open(p, 'rb'))
        sc = r['scores']
        n = len(sc['TE'])
        t = tier_of(r['group'])
        acc[t]['fused'].append(metrics(r['L'], np.array([fuse(rr['S'][k], sc['WALD'][k]) for k in range(n)]))['joint_auroc'])
        acc[t]['nonlinear'].append(metrics(r['L'], np.array([share(rr['S'][k]) for k in range(n)]))['joint_auroc'])
        if t == 'Climate':
            sub = 'MAOOAM' if 'atmos' in r['path'].lower() else 'ENSO'
            acc[sub]['fused'].append(acc[t]['fused'][-1])
            acc[sub]['nonlinear'].append(acc[t]['nonlinear'][-1])
    V[s] = {t: {k: dict(mean=float(np.mean(x)), n=len(x)) for k, x in d.items()} for t, d in acc.items()}
OUT['settings'] = V
json.dump(OUT, open(os.path.join(BASE, 'mechanisms_extended.json'), 'w'), indent=1)
print('written', os.path.join(BASE, 'mechanisms_extended.json'))
