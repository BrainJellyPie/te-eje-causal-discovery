"""Direction test for linear regressions with and without the past of the target (main Coupled setting).

For every true edge j -> i without the reverse edge, a score is counted as correct when its per-target
share of j -> i exceeds that of i -> j.  Output: results/direction_linear.pkl
"""
import os, sys, glob, pickle, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
from lib import delay_design, linear_wald, te_design
from method import share
from data import load

BASE = os.environ.get('RESULTS_DIR', 'results')


def var_granger(X, p):
    """Granger F statistic with the present and p - 1 past values of every variable."""
    Z, Y, v, l = delay_design(X, p - 1, 1)
    return linear_wald(Z, Y, v, X.shape[1])


def linear_target_delays(X, m, tau):
    """Linear regression on the present values and m delayed values of the target."""
    T, D = X.shape
    S = np.zeros((D, D))
    for i in range(D):
        Z, y, v, l = te_design(X, i, m=m, tau=tau)
        S[i] = linear_wald(Z, y[:, None], np.where(l == 0, v, -1), D)[0]   # test the present value of each source
    return S


out = {}
for p in sorted(glob.glob(BASE + '/cache/Coupled__*/*.pkl')):
    r = pickle.load(open(p, 'rb'))
    if r.get('skip'):
        continue
    L = r['L']
    D = L.shape[0]
    pairs = [(i, j) for i in range(D) for j in range(D) if i != j and L[i, j] == 1 and L[j, i] == 0]
    d = load(r['path'], r['kind'])
    vals = {}
    for X in d['X']:
        scores = {'linear, present values only': var_granger(X, 1), 'VAR-Granger, 2 lags': var_granger(X, 2),
                  'VAR-Granger, 3 lags': var_granger(X, 3), 'VAR-Granger, 5 lags': var_granger(X, 5),
                  'linear, target delays tau=8 m=2': linear_target_delays(X, 2, 8)}
        for name, S in scores.items():
            S = share(S)
            for i, j in pairs:
                x = np.log((S[i, j] + 1e-9) / (S[j, i] + 1e-9))
                vals.setdefault(name, []).append(1.0 if x > 0 else (0.5 if x == 0 else 0.0))
    for name, v in vals.items():
        out.setdefault(name, []).append(np.array(v))
pickle.dump(out, open(os.path.join(BASE, 'direction_linear.pkl'), 'wb'))
for name, a in out.items():
    print('%-34s datasets %d  correct %.4f' % (name, len(a), float(np.concatenate(a).mean())))
