"""Regret and lowest-tier summaries over all test conditions -> results/robustness.json"""
import os, json, numpy as np
BASE = os.environ.get('RESULTS_DIR', 'results')
S = json.load(open(os.path.join(BASE, 'summary.json')))['joint_auroc']
from aggregate import OURS, REIMPL, PUB_NAMES
cont = [OURS] + REIMPL + PUB_NAMES
conds = [c for c in S['conditions'] if all(m in S['conditions'][c] for m in cont)]
V = np.array([[S['conditions'][c][m] for m in cont] for c in conds])
best = V.max(1, keepdims=True)
out = {}
for k, m in enumerate(cont):
    reg = best[:, 0] - V[:, k]
    out[m] = dict(mean_regret=float(reg.mean()), max_regret=float(reg.max()),
                  within_0p03=float((reg <= 0.03).mean()), within_0p05=float((reg <= 0.05).mean()),
                  n_best=int((reg <= 1e-12).sum()),
                  worst_tier=float(min(S['tiers'][t][m] for t in ['Simple', 'Coupled', 'Climate'])),
                  frac_near_chance=float((V[:, k] < 0.55).mean()))
json.dump(dict(n_conditions=len(conds), metrics=out), open(os.path.join(BASE, 'robustness.json'), 'w'), indent=1)
print('conditions', len(conds))
for m in sorted(cont, key=lambda m: out[m]['mean_regret'])[:12]:
    o = out[m]
    print('%-20s regret %.3f max %.3f within.03 %.2f within.05 %.2f best %2d worst-tier %.3f near-chance %.2f' % (
        m[:20], o['mean_regret'], o['max_regret'], o['within_0p03'], o['within_0p05'], o['n_best'], o['worst_tier'], o['frac_near_chance']))
