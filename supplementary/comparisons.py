"""Per-dataset records and the comparisons of Tables III, IV, S11 and S14.

  fusion   : other nonlinear scores fused with the linear component in the same way as in TE-EJE,
             and the effect of the per-target shares
  paired   : paired differences of TE-EJE against every method over datasets (Wilcoxon test)
  rank*    : average rank, regret and wins over the test conditions
  tiers    : tier scores and macro score of every method
Outputs: results/records.pkl and results/comparisons.json.  hierarchical_bootstrap.py adds the
resampling of whole systems to the paired comparisons.
"""
import os, sys, glob, json, pickle, warnings
import numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon, rankdata
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
from aggregate import metrics, REIMPL, PUB, tier_of
from method import fuse, share
from data import published_scores

BASE = os.environ.get('RESULTS_DIR', 'results')


def system_of(r):
    """Group of related datasets: the flow (Simple), the root systems (Coupled) or the climate model."""
    b = os.path.basename(r['path'])
    if r['group'] == 'Simple':
        return 'S:' + r['name']
    if r['group'] == 'Climate':
        return 'C:' + ('MAOOAM' if 'atmos' in r['path'].lower() else 'XRO')
    fam = b.split('_N')[0]
    return 'K:' + (fam if fam != 'SRANDOM' else r['path'])   # networks of randomly chosen systems: one group each


NONLINEAR = ['S-map', 'LLR Jacobian', 'Stein Jacobian', 'Kernel Granger', 'NG-RC Granger']
recs = []
for p in sorted(glob.glob(BASE + '/cache/*/*.pkl')):
    r = pickle.load(open(p, 'rb'))
    if r.get('skip'):
        continue
    sc = r['scores']
    TE, WA = sc['TE'], sc['WALD']
    n = len(TE)
    M = {'TE-EJE': np.array([fuse(TE[k], WA[k]) for k in range(n)])}
    for b in REIMPL:
        M[b] = sc[b]
    for nm in NONLINEAR:
        M[nm + ' + linear'] = np.array([fuse(sc[nm][k], WA[k]) for k in range(n)])
    M['S-map + linear (w=1)'] = np.array([fuse(sc['S-map'][k], WA[k], 1, 1) for k in range(n)])
    M['energy without target delays + linear'] = np.array([fuse(sc['EJE_state'][k], WA[k]) for k in range(n)])
    M['S-map, shares'] = np.array([share(s) for s in sc['S-map']])
    M['VAR-Granger, shares'] = np.array([share(s) for s in WA])
    M['TE-EJE without shares'] = np.array([fuse(TE[k], WA[k], use_share=False) for k in range(n)])
    rec = dict(path=r['path'], name=r['name'], group=r['group'], cond=r['cond'], tier=tier_of(r['group']),
               cluster=system_of(r), D=int(r['D']), m={})
    for nm, P in M.items():
        mm = metrics(r['L'], P)
        if r['Lc'] is not None and r['Lc'].min() < r['Lc'].max():
            mm['corr'] = metrics(r['Lc'], P)['joint_auroc']       # joint AUROC under the corrected labels
        rec['m'][nm] = mm
    for k, v in published_scores(r['path'], r['kind']).items():
        rec['m'][PUB[k] + ' [pub]'] = dict(joint_auroc=v['Joint_AUROC'])
    recs.append(rec)
pickle.dump(recs, open(os.path.join(BASE, 'records.pkl'), 'wb'))
print(len(recs), 'datasets')


def tier_means(name, metric='joint_auroc'):
    out = {}
    for t in ['Simple', 'Coupled', 'Climate']:
        v = [r['m'][name][metric] for r in recs if r['tier'] == t and name in r['m'] and np.isfinite(r['m'][name].get(metric, np.nan))]
        out[t] = float(np.mean(v)) if v else None
    ok = all(out[t] is not None for t in ['Simple', 'Coupled', 'Climate'])
    out['macro'] = float(np.mean([out[t] for t in ['Simple', 'Coupled', 'Climate']])) if ok else None
    return out


R = {}
names = ['TE-EJE', 'energy without target delays + linear', 'S-map + linear', 'S-map + linear (w=1)', 'LLR Jacobian + linear',
         'Stein Jacobian + linear', 'Kernel Granger + linear', 'NG-RC Granger + linear', 'VAR-Granger', 'VAR-Granger, shares',
         'S-map', 'S-map, shares', 'TE-EJE without shares']
R['fusion'] = {nm: tier_means(nm) for nm in names}
for nm in names[1:]:
    d = [r['m']['TE-EJE']['joint_auroc'] - r['m'][nm]['joint_auroc'] for r in recs]
    R['fusion'][nm]['delta'] = float(np.mean(d))
    R['fusion'][nm]['p'] = float(wilcoxon(d).pvalue)

R['paired'] = {}
for b in REIMPL + [v + ' [pub]' for v in PUB.values()]:
    rows = [(r['tier'], r['cluster'], r['m']['TE-EJE']['joint_auroc'] - r['m'][b]['joint_auroc']) for r in recs if b in r['m']]
    d = np.array([x[2] for x in rows])
    flows = defaultdict(list)
    for t, c, v in rows:
        if t == 'Simple':
            flows[c].append(v)
    fl = np.array([np.mean(v) for v in flows.values()])
    R['paired'][b] = dict(n_datasets=len(d), delta=float(d.mean()), p_dataset=float(wilcoxon(d).pvalue),
                          simple_flows=dict(n=len(fl), delta=float(fl.mean()), p=float(wilcoxon(fl).pvalue)))

cont = ['TE-EJE'] + REIMPL                     # the 13 methods with continuous scores
allm = cont + [v + ' [pub]' for v in PUB.values()]
cond = defaultdict(lambda: defaultdict(list))
for r in recs:
    for m in allm:
        if m in r['m']:
            cond[(r['group'], r['cond'])][m].append(r['m'][m]['joint_auroc'])


def rank_stats(methods, require):
    cs = [c for c in cond if all(m in cond[c] for m in require)]
    V = np.array([[np.mean(cond[c][m]) for m in methods] for c in cs])
    rk = np.array([rankdata(-v) for v in V])
    best = V.max(1, keepdims=True)
    reg = best - V
    return dict(n_conditions=len(cs), rank={m: float(x) for m, x in zip(methods, rk.mean(0))},
                regret_mean={m: float(x) for m, x in zip(methods, reg.mean(0))},
                regret_max={m: float(x) for m, x in zip(methods, reg.max(0))},
                wins={m: int(x) for m, x in zip(methods, (V == best).sum(0))})


R['rank23'] = rank_stats(allm, allm)           # 47 conditions with outputs of all 23 methods
R['rank13'] = rank_stats(cont, cont)           # all 53 conditions, 13 methods with continuous scores
R['rank13_on47'] = rank_stats(cont, allm)
R['tiers'] = {m: tier_means(m) for m in allm}
json.dump(R, open(os.path.join(BASE, 'comparisons.json'), 'w'), indent=1)
print('written', os.path.join(BASE, 'comparisons.json'))
