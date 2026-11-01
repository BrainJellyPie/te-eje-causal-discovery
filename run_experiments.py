"""Experiment driver (resumable).

For every file of every condition, computes the edge-score matrices of
  * our estimator's components (TE-EJE, local S-map EJE, linear-lag Wald) and ablation components,
  * 12 re-implemented baselines with continuous scores,
and stores them with the labels in  results/cache/<condition>/<file>.pkl.  Metrics are computed later by
aggregate.py, so that every number of the paper is regenerated from these caches.

usage: python3 run_experiments.py [split=test|val|all] [stride_factor=2] [only=<group>]
"""
import os, sys, time, pickle, warnings
import numpy as np
from multiprocessing import Pool
from data import all_conditions, load
from lib import delay_design, rff_energy_family, te_eje
from method import components as our_components
from baselines import BASELINES
warnings.filterwarnings('ignore')

OUT = os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'cache')


def run_file(job):
    path, kind, group, cond, out = job
    if os.path.exists(out):
        return out, 0.0
    d = load(path, kind)
    if d['L'].min() == d['L'].max():
        pickle.dump(dict(skip=True), open(out, 'wb'))
        return out, 0.0
    scores = {}; times = {}
    t_all = time.time()
    for x in d['X']:
        t = time.time(); oc = our_components(x); dt = time.time() - t
        for k, v in oc.items():
            scores.setdefault(k, []).append(v)
        times.setdefault('ours', []).append(dt)
        for name, fn in BASELINES.items():
            t = time.time()
            try:
                S = fn(x)
            except Exception:
                S = np.zeros((x.shape[1], x.shape[1]))
            times.setdefault(name, []).append(time.time() - t)
            scores.setdefault(name, []).append(np.nan_to_num(np.asarray(S, float)))
    res = dict(skip=False, L=d['L'], Lc=d['Lc'], name=d['name'], kind=kind, group=group, cond=cond, path=path,
               D=d['X'].shape[2], T=d['X'].shape[1],
               scores={k: np.array(v, dtype=np.float32) for k, v in scores.items()},
               times={k: float(np.mean(v)) for k, v in times.items()}, wall=time.time() - t_all)
    pickle.dump(res, open(out, 'wb'))
    return out, res['wall']


def jobs_for(split='test', stride_factor=2, only=None):
    J = []
    for g, c, kind, files, sp in all_conditions():
        if split != 'all' and sp != split:
            continue
        if only and g != only:
            continue
        stride = stride_factor if g == 'Coupled-factor' else 1
        cdir = os.path.join(OUT, (g + '__' + c).replace(' ', '_').replace('|', '').replace('=', '').replace('/', ''))
        os.makedirs(cdir, exist_ok=True)
        for f in files[::stride]:
            J.append((f, kind, g, c, os.path.join(cdir, os.path.basename(f).replace('.nc', '.pkl'))))
    return J


if __name__ == '__main__':
    split = sys.argv[1] if len(sys.argv) > 1 else 'test'
    sf = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    only = sys.argv[3] if len(sys.argv) > 3 else None
    J = jobs_for(split, sf, only)
    J.sort(key=lambda j: {'Simple': 0, 'Climate': 1, 'Coupled': 2, 'Coupled-factor': 3}[j[2]])
    todo = [j for j in J if not os.path.exists(j[4])]
    print(f'{len(J)} files, {len(todo)} to do', flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get('NP', '2'))) as p:
        for k, (o, w) in enumerate(p.imap_unordered(run_file, todo)):
            if k % 10 == 0:
                print(f'{k}/{len(todo)}  {time.time() - t0:.0f}s  last {w:.0f}s  {os.path.basename(os.path.dirname(o))}', flush=True)
    print('ALL_DONE %.0fs' % (time.time() - t0), flush=True)
