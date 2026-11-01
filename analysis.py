"""Mechanism analyses from the cached edge scores -> results/mechanisms.json

(1) cancellation: per true edge of the noise-free Simple tier, detection percentile of the edge score within its
    trajectory, binned by the cancellation index kappa = |E[d_j f_i]| / sqrt(E[(d_j f_i)^2]) of the true field.
(2) leakage: on Coupled core files, for every true off-diagonal edge j->i without the reverse edge, the log
    forward/reverse share ratio log(rho_ij / rho_ji) for the state-only and the target-embedded energies.
(3) runtime per method vs number of variables.
"""
import os, glob, json, pickle, warnings
import numpy as np
from collections import defaultdict
from scipy.stats import rankdata
from method import share, fuse
warnings.filterwarnings('ignore')
BASE = os.environ.get('RESULTS_DIR', 'results')
CANC = json.load(open(os.path.join(BASE, 'cancellation.json')))


def pct(S):
    """percentile rank of every entry within the matrix (0..1)."""
    r = rankdata(S.ravel()).reshape(S.shape)
    return (r - 1) / (S.size - 1)


out = {}
# (1) cancellation
methods = {'TE-EJE': lambda sc, k: fuse(sc['TE'][k], sc['WALD'][k]),
           'EJE energy (global)': lambda sc, k: sc['TE'][k],
           'S-map': lambda sc, k: sc['S-map'][k],
           'VAR-Granger': lambda sc, k: sc['VAR-Granger'][k],
           'PCMCI+ (ParCorr)': lambda sc, k: sc['PCMCI+ (ParCorr)'][k],
           'Gaussian FDT': lambda sc, k: sc['Gaussian FDT'][k],
           'VARLiNGAM': lambda sc, k: sc['VARLiNGAM'][k]}
edges = []
for p in glob.glob(BASE + '/cache/Simple__sigma0/*.pkl'):
    r = pickle.load(open(p, 'rb'))
    if r.get('skip') or r['name'] not in CANC or r['Lc'] is None:
        continue
    kap = np.array(CANC[r['name']]['kappa']); en = np.array(CANC[r['name']]['energy'])
    Lc = r['Lc']
    if kap.shape != Lc.shape:
        continue
    sc = r['scores']; n = len(sc['TE'])
    P = {m: np.mean([pct(f(sc, k)) for k in range(n)], 0) for m, f in methods.items()}
    for i in range(3):
        for j in range(3):
            if Lc[i, j] == 1 and en[i, j] > 1e-12:
                edges.append(dict(system=r['name'], i=i, j=j, kappa=float(kap[i, j]),
                                  **{m: float(P[m][i, j]) for m in methods}))
bins = [0, 0.05, 0.2, 0.5, 1.0001]
canc = {'bins': bins, 'n_edges': len(edges), 'edges': edges, 'binned': {}}
for m in methods:
    canc['binned'][m] = []
    for a, b in zip(bins[:-1], bins[1:]):
        v = [e[m] for e in edges if a <= e['kappa'] < b]
        canc['binned'][m].append(dict(mean=float(np.mean(v)) if v else None, se=float(np.std(v) / np.sqrt(len(v))) if v else None, n=len(v)))
out['cancellation'] = canc

# (2) leakage
leak = defaultdict(list)
for p in glob.glob(BASE + '/cache/Coupled__*/*.pkl'):
    r = pickle.load(open(p, 'rb'))
    if r.get('skip'):
        continue
    L = r['L']; sc = r['scores']; n = len(sc['TE']); D = L.shape[0]
    pairs = [(i, j) for i in range(D) for j in range(D) if i != j and L[i, j] == 1 and L[j, i] == 0]
    for k in range(n):
        for nm, S in [('state-only EJE', share(sc['EJE_state'][k])), ('target-embedded EJE', share(sc['TE'][k])),
                      ('VAR-Granger', share(sc['VAR-Granger'][k])), ('TE-EJE', fuse(sc['TE'][k], sc['WALD'][k]))]:
            for i, j in pairs:
                leak[nm].append(float(np.log((S[i, j] + 1e-9) / (S[j, i] + 1e-9))))
out['leakage'] = {k: dict(values=v[:20000], directional_accuracy=float(np.mean(np.array(v) > 0) + 0.5 * np.mean(np.array(v) == 0)), n=len(v))
                  for k, v in leak.items()}

# (3) runtime
rt = defaultdict(lambda: defaultdict(list))
for p in glob.glob(BASE + '/cache/*/*.pkl'):
    r = pickle.load(open(p, 'rb'))
    if r.get('skip'):
        continue
    for m, t in r['times'].items():
        rt[m][int(r['D'])].append(t)
out['runtime'] = {m: {str(D): float(np.mean(v)) for D, v in d.items()} for m, d in rt.items()}
json.dump(out, open(os.path.join(BASE, 'mechanisms.json'), 'w'))
print('cancellation edges', canc['n_edges'])
for m in methods:
    print('%-22s' % m, ' '.join('%.3f' % b['mean'] if b['mean'] is not None else ' -- ' for b in canc['binned'][m]),
          [b['n'] for b in canc['binned'][m]])
for k, v in out['leakage'].items():
    print('leak %-22s dir.acc %.3f n=%d' % (k, v['directional_accuracy'], v['n']))
