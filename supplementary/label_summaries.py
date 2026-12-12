"""Corrected labels from three summaries of the Jacobian along the attractor.

The corrected labels (make_corrected_labels.py) are the nonzero pattern of the root-mean-square Jacobian.
This script counts for how many of the 57 noise-free flows the mean absolute value, the maximum absolute
value and a stricter threshold on the root-mean-square value give the same label matrix.
"""
import os, sys, glob, json, warnings
import numpy as np, xarray as xr
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
warnings.filterwarnings('ignore')
import dysts.flows as flows
from data import ROOT

ref = json.load(open(os.path.join(HERE, 'corrected_labels.json')))
agree = {'mean_abs': 0, 'max_abs': 0, 'rms_1e-3': 0}
n = 0
for f in sorted(glob.glob(f'{ROOT}/cd_simple/simple/noise=0.00_confounder=False/data/*.nc')):
    name = os.path.basename(f).split('_N10')[0]
    X = xr.open_dataset(f).time_series.values
    m = getattr(flows, name)()
    P = X[::20].reshape(-1, 3)
    A = np.zeros((len(P), 3, 3))
    for k, x in enumerate(P):
        x = x.astype(float)
        for j in range(3):
            dx = np.zeros(3)
            dx[j] = 1e-6 * max(1, abs(x[j]))
            A[k, :, j] = (np.array(m.rhs(x + dx, 0.0), float) - np.array(m.rhs(x - dx, 0.0), float)) / (2 * dx[j])
    rms = np.sqrt((A ** 2).mean(0))
    mab = np.abs(A).mean(0)
    mx = np.abs(A).max(0)
    L = {'mean_abs': (mab > 1e-7 * mab.max()).astype(int).tolist(), 'max_abs': (mx > 1e-7 * mx.max()).astype(int).tolist(),
         'rms_1e-3': (rms > 1e-3 * rms.max()).astype(int).tolist()}
    n += 1
    for k in agree:
        agree[k] += int(L[k] == ref[name])
print('flows', n, 'identical label matrices:', agree)
