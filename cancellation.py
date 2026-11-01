"""Edge-level cancellation index from the true vector fields of the Simple tier.

For each system and edge j -> i, on attractor samples (noise-free data):
  mean_ij   = E_mu[ d_j f_i ]          (what linear / second-order methods see, cf. Stein's lemma)
  energy_ij = E_mu[ (d_j f_i)^2 ]       (Jacobian energy)
  kappa_ij  = |mean_ij| / sqrt(energy_ij)   in [0, 1];  kappa ~ 0  <=>  sign cancellation on the attractor.
Derivatives are taken in standardized coordinates (scale-free).
Output: results/cancellation.json
"""
import os, glob, json, warnings
import numpy as np, xarray as xr
warnings.filterwarnings('ignore')
import dysts.flows as flows
from data import ROOT

out = {}
for f in sorted(glob.glob(f'{ROOT}/cd_simple/simple/noise=0.00_confounder=False/data/*.nc')):
    name = os.path.basename(f).split('_N10')[0]
    X = xr.open_dataset(f).time_series.values.astype(float)        # (T, N, 3) raw coordinates
    P = X[::10].reshape(-1, X.shape[-1])
    P = P[np.all(np.isfinite(P), 1)]
    sd = P.std(0) + 1e-12
    m = getattr(flows, name)()
    J = []
    for x in P:
        Jx = np.zeros((3, 3))
        for j in range(3):
            dx = np.zeros(3); dx[j] = 1e-6 * max(1, abs(x[j]))
            Jx[:, j] = (np.array(m.rhs(x + dx, 0.0), float) - np.array(m.rhs(x - dx, 0.0), float)) / (2 * dx[j])
        J.append(Jx * sd[None, :] / sd[:, None])                    # standardized coordinates
    J = np.array(J)
    mean = J.mean(0); energy = (J ** 2).mean(0)
    kappa = np.abs(mean) / np.sqrt(energy + 1e-300)
    out[name] = dict(mean=mean.tolist(), energy=energy.tolist(), kappa=kappa.tolist())
RES = os.environ.get('RESULTS_DIR', 'results')
os.makedirs(RES, exist_ok=True)
json.dump(out, open(os.path.join(RES, 'cancellation.json'), 'w'))
k = np.concatenate([np.array(v['kappa']).ravel()[np.array(v['energy']).ravel() > 1e-12] for v in out.values()])
print(len(out), 'systems;', 'edges with kappa<0.1: %.1f%%' % (100 * (k < 0.1).mean()), 'kappa<0.3: %.1f%%' % (100 * (k < 0.3).mean()))
