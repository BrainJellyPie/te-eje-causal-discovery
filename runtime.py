"""Wall-clock time per trajectory of TE-EJE alone and of every re-implemented method, in one common sequential run.
-> results/runtime.json"""
import os, time, json, warnings, numpy as np
from data import all_conditions, load
from lib import te_eje, delay_design, linear_wald
from method import fuse
from baselines import BASELINES
warnings.filterwarnings('ignore')


def te_eje_full(x):
    TE, _ = te_eje(x, m=2, tau=8, lin_scale=0.0)
    Z, Y, v, l = delay_design(x, 4, 1)
    W = linear_wald(Z, Y, v, x.shape[1])
    return fuse(TE, W)


PICK = {2: ('Simple', 'sigma=1 +conf'), 3: ('Simple', 'sigma=1'), 4: ('Coupled-factor', 'hidden confounder | nonlinear sigma=1'),
        5: ('Coupled', 'nonlinear sigma=1'), 10: ('Coupled-factor', 'nodes=10 | nonlinear sigma=1')}
conds = {(g, c): (kind, files) for g, c, kind, files, sp in all_conditions()}
methods = {'TE-EJE': te_eje_full, **BASELINES}
out = {m: {} for m in methods}
for D, key in PICK.items():
    kind, files = conds[key]
    xs = []
    for f in files:
        d = load(f, kind)
        if d['L'].min() == d['L'].max() or d['X'].shape[2] != D:
            continue
        xs += [d['X'][k] for k in range(5)]
        if len(xs) >= 10:
            break
    for m, fn in methods.items():
        ts = []
        for x in xs:
            t = time.perf_counter(); fn(x); ts.append(time.perf_counter() - t)
        out[m][str(D)] = float(np.median(ts))
    print(D, len(xs), {m: round(out[m][str(D)], 3) for m in ['TE-EJE', 'Kernel Granger', 'PCMCI+ (ParCorr)', 'VAR-Granger', 'S-map']}, flush=True)
json.dump(out, open(os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'runtime.json'), 'w'), indent=1)
print('DONE')
