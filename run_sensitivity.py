"""Hyper-parameter sensitivity (validation split only) and series-length robustness (test subset).

usage: python3 run_sensitivity.py sens|length
outputs: results/sensitivity.json, results/length.json
"""
import os, sys, json, time, pickle, warnings
import numpy as np
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score
from data import all_conditions, load
from lib import te_eje, delay_design, linear_wald
from method import fuse, share
from baselines import BASELINES
warnings.filterwarnings('ignore')
BASE = os.environ.get('RESULTS_DIR', 'results')

SENS = {'tau=2': dict(tau=2), 'tau=4': dict(tau=4), 'tau=8': dict(tau=8), 'tau=16': dict(tau=16),
        'm=1': dict(m=1), 'm=3': dict(m=3), 'nf=100': dict(nf=100), 'nf=500': dict(nf=500)}


def jauc(L, P):
    Ls = np.repeat(L[None], len(P), 0)
    return float(roc_auc_score(Ls.ravel(), np.nan_to_num(np.asarray(P)).ravel()))


def sens_job(a):
    path, kind, key = a
    d = load(path, kind)
    if d['L'].min() == d['L'].max():
        return None
    out = {}
    W = []
    for x in d['X']:
        Z, Y, v, l = delay_design(x, 4, 1); W.append(linear_wald(Z, Y, v, x.shape[1]))
    for name, kw in SENS.items():
        kw = dict(kw); tau = kw.pop('tau', 8); m = kw.pop('m', 2)
        TE = [te_eje(x, m=m, tau=tau, lin_scale=0.0, **kw)[0] for x in d['X']]
        out[name] = {'fused': jauc(d['L'], [fuse(t, w) for t, w in zip(TE, W)]),
                     'te_share': jauc(d['L'], [share(t) for t in TE])}
    return key, path, out


LEN_BASE = ['VAR-Granger', 'PCMCI+ (ParCorr)', 'S-map', 'Kernel Granger']


def len_job(a):
    path, kind, key = a
    d = load(path, kind)
    if d['L'].min() == d['L'].max():
        return None
    out = {}
    for T in [250, 500, 1000]:
        Xs = d['X'][:, :T]
        Xs = (Xs - Xs.mean((0, 1), keepdims=True)) / (Xs.std((0, 1), keepdims=True) + 1e-8)
        res = {}
        TE, W = [], []
        for x in Xs:
            TE.append(te_eje(x, lin_scale=0.0)[0])
            Z, Y, v, l = delay_design(x, 4, 1); W.append(linear_wald(Z, Y, v, x.shape[1]))
        res['TE-EJE'] = jauc(d['L'], [fuse(t, w) for t, w in zip(TE, W)])
        for b in LEN_BASE:
            res[b] = jauc(d['L'], [BASELINES[b](x) for x in Xs])
        out[T] = res
    return key, path, out


if __name__ == '__main__':
    mode = sys.argv[1]
    jobs = []
    for g, c, kind, files, split in all_conditions():
        if mode == 'sens' and split == 'val':
            sel = files[::5] if kind == 'coupled' else files[::10]
            jobs += [(f, kind, f'{g} | {c}') for f in sel]
        if mode == 'length' and split == 'test' and g in ('Simple', 'Coupled'):
            if g == 'Simple' and c not in ('sigma=0', 'sigma=1'):
                continue
            if g == 'Coupled' and not c.endswith('sigma=0'):
                continue
            sel = files[::4] if kind == 'simple' else files[::3]
            jobs += [(f, kind, f'{g} | {c}') for f in sel]
    print(mode, len(jobs), 'jobs', flush=True)
    fn = sens_job if mode == 'sens' else len_job
    t0 = time.time(); R = []
    with Pool(int(os.environ.get('NP', os.cpu_count() or 1))) as p:
        for k, r in enumerate(p.imap_unordered(fn, jobs)):
            if r:
                R.append(r)
            if k % 10 == 0:
                print(k, '%.0fs' % (time.time() - t0), flush=True)
    json.dump(R, open(os.path.join(BASE, 'sensitivity.json' if mode == 'sens' else 'length.json'), 'w'))
    print('DONE', flush=True)
