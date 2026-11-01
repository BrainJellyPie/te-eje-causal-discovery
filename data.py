"""CausalDynamics loaders, condition lists and the validation / test split.

Label convention used everywhere in this code: L[i, j] = 1  <=>  edge j -> i  (row = target).
 * Simple / Climate files store Jacobian-type labels (row = target) -> used as is.
 * Coupled files store adjacency_matrix_summary[node_in, node_out] (row = source) -> transposed.
"""
import os, glob, json
import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('CD_DATA', os.path.join(HERE, 'data'))
_GTC_PATH = os.path.join(HERE, 'corrected_labels.json')   # written by make_corrected_labels.py
GTC = json.load(open(_GTC_PATH)) if os.path.exists(_GTC_PATH) else {}

CORE = 'systems=5_confounder=False_standardize=True_timelag=0_activation=none'
COUPLINGS = ['linear', 'nonlinear', 'periodic']
FACTORS = {  # one-factor-at-a-time variations around the core Coupled configuration
    'nodes=3': 'systems=3_confounder=False_standardize=True_timelag=0_activation=none',
    'nodes=10': 'systems=10_confounder=False_standardize=True_timelag=0_activation=none',
    'mixed activation': 'systems=5_confounder=False_standardize=True_timelag=0_activation=mixed',
    'time lag': 'systems=5_confounder=False_standardize=True_timelag=1_activation=none',
    'hidden confounder': 'systems=5_confounder=True_standardize=True_timelag=0_activation=none',
    'no standardisation': 'systems=5_confounder=False_standardize=False_timelag=0_activation=none',
}


def standardize(X):
    X = np.nan_to_num(np.asarray(X, float))
    return (X - X.mean((0, 1), keepdims=True)) / (X.std((0, 1), keepdims=True) + 1e-8)


def load(path, kind):
    """Return dict(X=(N,T,D) standardized, L=(D,D) row=target, Lc=corrected labels or None, name, kind)."""
    ds = xr.open_dataset(path)
    X = ds.time_series.values
    if X.ndim == 4:                       # partially observed: first coordinate of every node (official protocol)
        X = X[..., 0]
    X = standardize(X.transpose(1, 0, 2))
    name = os.path.basename(path).split('_N10')[0]
    Lc = None
    if kind == 'coupled':
        L = (ds.adjacency_matrix_summary.values if 'adjacency_matrix_summary' in ds else ds.adjacency_matrix.values).T
    else:
        L = ds.adjacency_matrix.values
        if kind == 'simple' and name in GTC and 'dim_in' in ds.coords:
            dims = list(ds.dim_in.values)
            Lc = np.array(GTC[name])[np.ix_(dims, dims)]
    L = (np.asarray(L) > 0).astype(int)
    ds.close()
    return dict(X=X, L=L, Lc=Lc, name=name, kind=kind)


def simple_files(cond):
    return sorted(glob.glob(f'{ROOT}/cd_simple/simple/{cond}/data/*.nc'))


def coupled_files(cfg):
    return sorted(glob.glob(f'{ROOT}/cd_coupled/coupled/{cfg}/data/*.nc'))


def climate_files(sub):
    return sorted(glob.glob(f'{ROOT}/cd_climate/climate/{sub}/data/*.nc'))


def all_conditions():
    """List of (group, condition_label, kind, files, split)."""
    C = []
    for nz in ['0.00', '0.50', '1.00', '1.50', '2.00']:
        for cf in ['False', 'True']:
            split = 'val' if nz in ('0.50', '1.50') else 'test'
            C.append(('Simple', f'sigma={float(nz):g}' + (' +conf' if cf == 'True' else ''), 'simple',
                      simple_files(f'noise={nz}_confounder={cf}'), split))
    for c in COUPLINGS:
        for nz in ['0.00', '0.50', '1.00', '1.50', '2.00']:
            split = 'val' if nz in ('0.50', '1.50') else 'test'
            C.append(('Coupled', f'{c} sigma={float(nz):g}', 'coupled',
                      coupled_files(f'coupling={c}_noise={nz}_{CORE}'), split))
    for fac, cfg in FACTORS.items():
        for c in COUPLINGS:
            for nz in ['0.00', '1.00']:
                C.append(('Coupled-factor', f'{fac} | {c} sigma={float(nz):g}', 'coupled',
                          coupled_files(f'coupling={c}_noise={nz}_{cfg}'), 'test'))
    C.append(('Climate', 'ENSO modes', 'climate', climate_files('coupled_enso_modes'), 'test'))
    C.append(('Climate', 'Atmos-ocean', 'climate', climate_files('coupled_atmos_ocean'), 'test'))
    return C


def published_scores(path, kind):
    """Official per-file scores of the 10 published baselines (binary outputs, official orientation)."""
    if kind == 'simple':
        cond = path.split('/')[-3]
        d = f'{ROOT}/cd_simple_out/simple/{cond}/eval'
    elif kind == 'coupled':
        cond = path.split('/')[-3]
        d = f'{ROOT}/cd_coupled/out/coupled/{cond}/eval'
    else:
        sub = path.split('/')[-3]
        d = f'{ROOT}/cd_climate_out/climate/{sub}/eval'
    base = os.path.basename(path)
    out = {}
    if not os.path.isdir(d):
        return out
    for m in sorted(os.listdir(d)):
        f = os.path.join(d, m, base)
        if os.path.exists(f):
            ds = xr.open_dataset(f)
            out[m] = {k: float(ds[k].values) for k in ['Joint_AUROC', 'Individual_AUROC', 'Joint_AUPRC']}
            ds.close()
    return out
