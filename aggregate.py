"""Aggregate the cached edge scores into the JSON files every figure and table is drawn from.

outputs (results/):
  per_file.json      one record per (file, method): Joint/Individual AUROC, Joint AUPRC, off-diagonal AUROC,
                     corrected-label AUROC (Simple)
  summary.json       condition / tier means, macro scores, average ranks, paired tests vs every baseline
  paper_tables.txt   human-readable tables
"""
import os, glob, json, pickle, sys, warnings
import numpy as np
from collections import defaultdict
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import wilcoxon, rankdata
from method import fuse, share, rank01
from data import published_scores
warnings.filterwarnings('ignore')

BASE = os.environ.get('RESULTS_DIR', 'results')
CACHE = os.path.join(BASE, 'cache')
OURS = 'TE-EJE'
REIMPL = ['VAR-Granger', 'PCMCI+ (ParCorr)', 'VARLiNGAM', 'DYNOTEARS', 'Kernel Granger', 'NG-RC Granger', 'CCM',
          'TSCI', 'S-map', 'LLR Jacobian', 'Stein Jacobian', 'Gaussian FDT']
PUB = {'pcmciplus': 'PCMCI+', 'fpcmci': 'F-PCMCI', 'varlingam': 'VARLiNGAM', 'dynotears': 'DYNOTEARS',
       'ngc_lstm': 'NGC-LSTM', 'tsci': 'TSCI', 'cutsplus': 'CUTS+', 'rcd': 'RCD', 'grasp': 'GRaSP', 'tcdf': 'TCDF'}
PUB_NAMES = [v + ' [pub]' for v in PUB.values()]


def modified_versions(sc):
    """name -> (N, D, D) score array, built from cached components."""
    TE, WA, ST, SM = sc['TE'], sc['WALD'], sc['EJE_state'], sc['S-map']
    n = len(TE)
    A = {
        OURS: np.array([fuse(TE[k], WA[k]) for k in range(n)]),
        'without target delays': np.array([fuse(ST[k], WA[k]) for k in range(n)]),
        'without shares': np.array([fuse(TE[k], WA[k], use_share=False) for k in range(n)]),
        'without linear component': np.array([share(TE[k]) for k in range(n)]),
        'without nonlinear component': np.array([share(WA[k]) for k in range(n)]),
        'equal weights (w=1)': np.array([fuse(TE[k], WA[k], 1, 1) for k in range(n)]),
        'nonlinear only, no shares': TE,
        'nonlinear only, no target delays': np.array([share(ST[k]) for k in range(n)]),
    }
    for w in [0.5, 1, 1.5, 2, 3, 4, 6]:
        A[f'w={w}'] = np.array([fuse(TE[k], WA[k], w, 1) for k in range(n)])
    return A


def metrics(L, P):
    P = np.nan_to_num(np.asarray(P, float))
    n, D, _ = P.shape
    Ls = np.repeat(L[None], n, 0)
    out = {}
    out['joint_auroc'] = roc_auc_score(Ls.ravel(), P.ravel())
    out['joint_auprc'] = average_precision_score(Ls.ravel(), P.ravel())
    ind = [roc_auc_score(L.ravel(), p.ravel()) for p in P]
    out['indiv_auroc'] = float(np.mean(ind))
    off = ~np.eye(D, dtype=bool)
    lo = Ls[:, off]
    out['offdiag_auroc'] = roc_auc_score(lo.ravel(), P[:, off].ravel()) if lo.min() < lo.max() else np.nan
    return out


def tier_of(group):
    return {'Simple': 'Simple', 'Coupled': 'Coupled', 'Coupled-factor': 'Coupled', 'Climate': 'Climate'}[group]


def build_records():
    recs = []
    for p in sorted(glob.glob(CACHE + '/*/*.pkl')):
        rp = p[:-4] + '.rec'
        if os.path.exists(rp) and os.path.getmtime(rp) >= os.path.getmtime(p) and os.path.getmtime(rp) >= os.path.getmtime(__file__):
            rec = pickle.load(open(rp, 'rb'))
            if rec is not None:
                recs.append(rec)
            continue
        r = pickle.load(open(p, 'rb'))
        if r.get('skip'):
            pickle.dump(None, open(rp, 'wb'))
            continue
        sc = r['scores']
        methods = modified_versions(sc)
        for b in REIMPL:
            methods[b] = sc[b]
            methods[b + ' +share'] = np.array([share(s) for s in sc[b]])
        rec = dict(file=os.path.basename(r['path']), name=r['name'], group=r['group'], cond=r['cond'], kind=r['kind'],
                   tier=tier_of(r['group']), D=int(r['D']), times=r['times'], m={})
        for name, P in methods.items():
            mm = metrics(r['L'], P)
            if r['Lc'] is not None and r['Lc'].min() < r['Lc'].max():
                mm['joint_auroc_corr'] = metrics(r['Lc'], P)['joint_auroc']
            rec['m'][name] = mm
        for k, v in published_scores(r['path'], r['kind']).items():
            rec['m'][PUB[k] + ' [pub]'] = dict(joint_auroc=v['Joint_AUROC'], indiv_auroc=v['Individual_AUROC'],
                                               joint_auprc=v['Joint_AUPRC'])
        pickle.dump(rec, open(rp, 'wb'))
        recs.append(rec)
    return recs


def summarize(recs, metric='joint_auroc'):
    cond_vals = defaultdict(lambda: defaultdict(list))
    tier_vals = defaultdict(lambda: defaultdict(list))
    file_vals = defaultdict(dict)
    for r in recs:
        key = (r['group'], r['cond'])
        for m, mm in r['m'].items():
            v = mm.get(metric)
            if v is None or not np.isfinite(v):
                continue
            cond_vals[key][m].append(v)
            tier_vals[r['tier']][m].append(v)
            file_vals[(r['group'], r['cond'], r['file'])][m] = v
    S = {'conditions': {}, 'tiers': {}, 'macro': {}, 'n_files': {}}
    for (g, c), d in cond_vals.items():
        S['conditions'][f'{g} | {c}'] = {m: float(np.mean(v)) for m, v in d.items()}
        S['n_files'][f'{g} | {c}'] = len(next(iter(d.values())))
    for t, d in tier_vals.items():
        S['tiers'][t] = {m: float(np.mean(v)) for m, v in d.items()}
    tiers = [t for t in ['Simple', 'Coupled', 'Climate'] if t in S['tiers']]
    allm = set.intersection(*[set(S['tiers'][t]) for t in tiers])
    S['macro'] = {m: float(np.mean([S['tiers'][t][m] for t in tiers])) for m in allm}
    # average rank over conditions (methods present in every condition)
    contenders = [OURS] + REIMPL + PUB_NAMES
    conds = [c for c in S['conditions'] if all(m in S['conditions'][c] for m in contenders)]
    ranks = []
    for c in conds:
        v = np.array([S['conditions'][c][m] for m in contenders])
        ranks.append(rankdata(-v))
    S['avg_rank'] = {m: float(r) for m, r in zip(contenders, np.mean(ranks, 0))} if ranks else {}
    S['rank_conditions'] = len(conds)
    # paired tests over files (ours vs each baseline), per tier and overall
    tests = {}
    for b in REIMPL + PUB_NAMES:
        for scope in ['Simple', 'Coupled', 'Climate', 'all']:
            o, q = [], []
            for (g, c, f), d in file_vals.items():
                if scope != 'all' and tier_of(g) != scope:
                    continue
                if OURS in d and b in d:
                    o.append(d[OURS]); q.append(d[b])
            if len(o) > 5:
                o, q = np.array(o), np.array(q)
                try:
                    p = wilcoxon(o, q).pvalue
                except ValueError:
                    p = 1.0
                tests.setdefault(b, {})[scope] = dict(n=len(o), mean_diff=float(np.mean(o - q)), win=float(np.mean(o > q)),
                                                      tie=float(np.mean(o == q)), p=float(p))
    S['tests'] = tests
    # per-condition wins of ours against every contender
    S['cond_wins'] = {b: int(sum(S['conditions'][c][OURS] > S['conditions'][c][b] for c in conds)) for b in contenders if b != OURS}
    return S


if __name__ == '__main__':
    recs = build_records()
    json.dump(recs, open(os.path.join(BASE, 'per_file.json'), 'w'))
    out = {m: summarize(recs, m) for m in ['joint_auroc', 'indiv_auroc', 'joint_auprc', 'offdiag_auroc', 'joint_auroc_corr']}
    json.dump(out, open(os.path.join(BASE, 'summary.json'), 'w'), indent=1)
    S = out['joint_auroc']
    lines = [f'files: {len(recs)}', '']
    lines.append('%-30s %8s %8s %8s %8s %6s' % ('method', 'Simple', 'Coupled', 'Climate', 'macro', 'rank'))
    for m in sorted(S['macro'], key=lambda m: -S['macro'][m]):
        if '+share' in m or m.startswith('w='):
            continue
        lines.append('%-30s %8.3f %8.3f %8.3f %8.3f %6s' % (m[:30], S['tiers'].get('Simple', {}).get(m, np.nan),
                                                           S['tiers'].get('Coupled', {}).get(m, np.nan),
                                                           S['tiers'].get('Climate', {}).get(m, np.nan), S['macro'][m],
                                                           '%.2f' % S['avg_rank'][m] if m in S['avg_rank'] else ''))
    lines += ['', 'per condition (Joint AUROC):']
    for c, d in S['conditions'].items():
        best_b = max((b for b in d if b in REIMPL + PUB_NAMES), key=lambda b: d[b])
        lines.append('%-48s n=%3d  ours %.3f | best baseline %-18s %.3f | VAR %.3f' % (
            c[:48], S['n_files'][c], d.get(OURS, np.nan), best_b, d[best_b], d.get('VAR-Granger', np.nan)))
    open(os.path.join(BASE, 'paper_tables.txt'), 'w').write('\n'.join(lines))
    print('\n'.join(lines))
