"""Hierarchical bootstrap of the paired differences (Table S12).

Within each tier, groups of related datasets (flows of the Simple tier, root systems of the Coupled tier,
the two climate models) are resampled with replacement, and then datasets within each sampled group.
Reads results/records.pkl and adds the intervals and p values to results/comparisons.json
(run comparisons.py first).
"""
import os, json, pickle
import numpy as np
from collections import defaultdict

BASE = os.environ.get('RESULTS_DIR', 'results')
recs = pickle.load(open(os.path.join(BASE, 'records.pkl'), 'rb'))
R = json.load(open(os.path.join(BASE, 'comparisons.json')))
rng = np.random.default_rng(0)
NB = 20000


def pval(b):
    return float(max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1.0 / NB))


for b in R['paired']:
    rows = [(r['tier'], r['cluster'], r['m']['TE-EJE']['joint_auroc'] - r['m'][b]['joint_auroc']) for r in recs if b in r['m']]
    struct = defaultdict(lambda: defaultdict(list))
    for t, c, v in rows:
        struct[t][c].append(v)
    tiers = {t: [np.array(v) for v in cl.values()] for t, cl in struct.items()}
    sums = {t: np.empty(NB) for t in tiers}
    cnts = {t: np.empty(NB) for t in tiers}
    for t, cls in tiers.items():
        for k in range(NB):
            pick = rng.integers(0, len(cls), len(cls))
            xs = np.concatenate([cls[q][rng.integers(0, len(cls[q]), len(cls[q]))] for q in pick])
            sums[t][k] = xs.sum()
            cnts[t][k] = len(xs)
    pooled = sum(sums.values()) / sum(cnts.values())
    tier_ci = {}
    for t, cls in tiers.items():
        tb = sums[t] / cnts[t]
        tier_ci[t] = dict(delta=float(np.concatenate(cls).mean()), ci=[float(x) for x in np.percentile(tb, [2.5, 97.5])], p=pval(tb))
    if len(tiers) == 3:
        mb = np.mean([sums[t] / cnts[t] for t in tiers], 0)
        tier_ci['macro'] = dict(delta=float(np.mean([tier_ci[t]['delta'] for t in tiers])),
                                ci=[float(x) for x in np.percentile(mb, [2.5, 97.5])], p=pval(mb))
    q = R['paired'][b]
    q.update(ci_hier=[float(x) for x in np.percentile(pooled, [2.5, 97.5])], p_hier=pval(pooled), tier_system=tier_ci,
             n_clusters={t: len(c) for t, c in tiers.items()})
    print('%-26s all datasets [%.3f, %.3f]  p %.4f' % (b, *q['ci_hier'], q['p_hier']), flush=True)
json.dump(R, open(os.path.join(BASE, 'comparisons.json'), 'w'), indent=1)
