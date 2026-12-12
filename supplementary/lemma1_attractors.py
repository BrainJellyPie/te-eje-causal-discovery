"""Linear regression coefficients versus mean sensitivity on the attractors of the 57 noise-free flows.

For each flow, the true velocity is regressed linearly on the state over attractor samples.  The
coefficient of s_j for f_i, divided by the root-mean-square sensitivity E_ij, is compared with the mean
sensitivity M_ij / E_ij (Lemma 1 gives equality for Gaussian states).  Requires results/cancellation.json
(cancellation.py).  Output: results/lemma1_attractors.json
"""
import os, sys, glob, json, warnings
import numpy as np, xarray as xr
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
import dysts.flows as flows
from data import ROOT

BASE = os.environ.get('RESULTS_DIR', 'results')
C = json.load(open(os.path.join(BASE, 'cancellation.json')))
B, Mv, K = [], [], []
for f in sorted(glob.glob(f'{ROOT}/cd_simple/simple/noise=0.00_confounder=False/data/*.nc')):
    name = os.path.basename(f).split('_N10')[0]
    X = xr.open_dataset(f).time_series.values.reshape(-1, 3)[::5].astype(float)
    m = getattr(flows, name)()
    Fv = np.array([m.rhs(x, 0.0) for x in X], float)
    Xc = X - X.mean(0)
    Fc = Fv - Fv.mean(0)
    beta = np.linalg.solve(Xc.T @ Xc, Xc.T @ Fc).T          # beta[i, j]: coefficient of s_j for f_i
    M = np.array(C[name]['mean'])
    En = np.array(C[name]['energy'])
    kap = np.array(C[name]['kappa'])
    for i in range(3):
        for j in range(3):
            if i != j and En[i, j] > 1e-9:
                B.append(beta[i, j] / En[i, j])
                Mv.append(M[i, j] / En[i, j])
                K.append(kap[i, j])
B, Mv, K = map(np.array, (B, Mv, K))
bins = [(0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]
out = dict(n=len(B), pearson=float(pearsonr(B, Mv)[0]), spearman=float(spearmanr(B, Mv)[0]),
           abs_coefficient_by_kappa={f'{a}-{b}': float(np.mean(np.abs(B[(K >= a) & (K < b)]))) for a, b in bins},
           n_by_kappa={f'{a}-{b}': int(((K >= a) & (K < b)).sum()) for a, b in bins})
json.dump(out, open(os.path.join(BASE, 'lemma1_attractors.json'), 'w'), indent=1)
print(out)
