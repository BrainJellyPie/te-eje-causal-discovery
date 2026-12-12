"""Simple-tier joint AUROC under the official and the corrected labels on the same datasets (Sec. S6).

Datasets whose corrected labels contain no absent edge have no AUROC under these labels and are left out
of both scores.  Requires results/records.pkl (comparisons.py).
"""
import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aggregate import REIMPL

BASE = os.environ.get('RESULTS_DIR', 'results')
recs = [r for r in pickle.load(open(os.path.join(BASE, 'records.pkl'), 'rb')) if r['tier'] == 'Simple']
METHODS = ['TE-EJE'] + REIMPL
print('%-20s %8s %8s %10s %10s %8s' % ('method', 'all', 'n_all', 'official', 'corrected', 'gain'))
for m in METHODS:
    a = [r['m'][m]['joint_auroc'] for r in recs if m in r['m']]
    sel = [r for r in recs if m in r['m'] and 'corr' in r['m'][m]]
    if not sel:
        continue
    off = np.mean([r['m'][m]['joint_auroc'] for r in sel])
    cor = np.mean([r['m'][m]['corr'] for r in sel])
    print('%-20s %8.3f %8d %10.3f %10.3f %+8.3f   (%d datasets)' % (m, np.mean(a), len(a), off, cor, cor - off, len(sel)))
