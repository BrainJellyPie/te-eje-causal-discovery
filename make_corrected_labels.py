"""Corrected Simple-tier labels: nonzero pattern of the root-mean-square Jacobian of the true vector field
over attractor samples, with the actual parameters of each system -> corrected_labels.json"""
import os, glob, json, warnings
import numpy as np, xarray as xr
import dysts.flows as flows
from data import ROOT, HERE
warnings.filterwarnings('ignore')

gt = {}
for f in sorted(glob.glob(f'{ROOT}/cd_simple/simple/noise=0.00_confounder=False/data/*.nc')):
    name = os.path.basename(f).split('_N10')[0]
    X = xr.open_dataset(f).time_series.values
    m = getattr(flows, name)()
    P = X[::20].reshape(-1, 3)
    J = np.zeros((3, 3))
    for x in P:
        x = x.astype(float)
        for j in range(3):
            dx = np.zeros(3); dx[j] = 1e-6 * max(1, abs(x[j]))
            J[:, j] += ((np.array(m.rhs(x + dx, 0.0), float) - np.array(m.rhs(x - dx, 0.0), float)) / (2 * dx[j])) ** 2
    J = np.sqrt(J / len(P))
    gt[name] = (J > 1e-7 * J.max()).astype(int).tolist()
json.dump(gt, open(os.path.join(HERE, 'corrected_labels.json'), 'w'))
print(len(gt), 'systems')
