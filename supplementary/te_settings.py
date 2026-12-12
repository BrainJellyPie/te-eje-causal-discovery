"""Nonlinear component of TE-EJE with other target-delay settings or other random features.

usage:  python supplementary/te_settings.py <Coupled|Climate|all> <setting>[,<setting>...]

A setting is written  tau<spacing>_m<number of delays>_s<random-feature seed>.  The paper uses
  tau8_m1_s0, tau8_m3_s0, tau8_m4_s0, tau8_m6_s0             number of delays          (Coupled; m=1 and 3 also Climate)
  tau1_m2_s0, tau2_m2_s0, tau4_m2_s0, tau16_m2_s0            spacing of the delays     (Coupled; tau=2, 4, 16 also Climate)
  tau8_m2_s1, tau8_m2_s2                                     other random features     (all tiers)
tau8_m2_s0 is the setting of TE-EJE itself.  Scores are written to
results/settings/<setting>/<condition>/<file>.pkl and summarized by mechanisms_extended.py.
"""
import os, sys, time, pickle, warnings
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
from data import all_conditions, load
from lib import te_eje

OUT = os.path.join(os.environ.get('RESULTS_DIR', 'results'), 'settings')


def parse(setting):
    t, m, s = setting.split('_')
    return int(t[3:]), int(m[1:]), int(s[1:])


def job(a):
    path, kind, cdir, setting = a
    out = os.path.join(OUT, setting, cdir, os.path.basename(path).replace('.nc', '.pkl'))
    if os.path.exists(out):
        return 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d = load(path, kind)
    if d['L'].min() == d['L'].max():
        pickle.dump(dict(skip=True), open(out, 'wb'))
        return 0
    tau, m, seed = parse(setting)
    S = np.array([te_eje(x, m=m, tau=tau, lin_scale=0.0, seed=seed)[0] for x in d['X']], dtype=np.float32)
    pickle.dump(dict(skip=False, S=S, L=d['L'], path=path), open(out, 'wb'))
    return 1


if __name__ == '__main__':
    group, settings = sys.argv[1], sys.argv[2].split(',')
    jobs = []
    for g, c, kind, files, split in all_conditions():
        if split != 'test' or (group != 'all' and g != group):
            continue
        cdir = (g + '__' + c).replace(' ', '_').replace('|', '').replace('=', '').replace('/', '')
        step = 4 if g == 'Coupled-factor' else 1      # every fourth dataset of the design factors
        for s in settings:
            jobs += [(f, kind, cdir, s) for f in files[::step]]
    print(len(jobs), 'datasets', flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get('NP', os.cpu_count() or 1))) as p:
        for k, _ in enumerate(p.imap_unordered(job, jobs)):
            if k % 50 == 0:
                print(k, '%.0fs' % (time.time() - t0), flush=True)
