"""Re-implemented baselines with continuous edge scores.

Every function takes one standardized trajectory X (T, D) and returns S (D, D) with S[i, j] = evidence for j -> i.
"""
import itertools
import warnings
import numpy as np
import scipy
from scipy.special import logsumexp
from scipy.optimize import minimize
from lib import delay_design, linear_wald, smap_energy, kernel_granger, blocked_folds, _ridge_cv_errors

warnings.filterwarnings('ignore')


# Granger family
def var_granger(X, p=5):
    Z, Y, v, l = delay_design(X, p - 1, 1)
    return linear_wald(Z, Y, v, X.shape[1])


def kgc(X):
    """Kernel (RFF) Granger causality on lags 1..3 (Marinazzo et al., PRL 2008, random-feature version)."""
    Z, Y, v, l = delay_design(X, 2, 1)
    return kernel_granger(Z, Y, v, X.shape[1])


def ngrc_granger(X, k=2, s=2, lams=(1e-6, 1e-4, 1e-2, 1e-1)):
    """Next-generation reservoir computing (Gauthier et al., Nat. Commun. 2021) Granger index:
    linear + quadratic monomials of delays; log CV-error ratio when every feature that involves source j is removed."""
    T, D = X.shape
    Z, Y, v, l = delay_design(X, k - 1, s)
    pairs = list(itertools.combinations_with_replacement(range(Z.shape[1]), 2))
    Q = np.stack([Z[:, a] * Z[:, b] for a, b in pairs], 1)
    F = np.hstack([np.ones((len(Z), 1)), Z, Q])
    F = (F - F.mean(0)) / (F.std(0) + 1e-12); F[:, 0] = 1
    owner = [set()] + [{v[c]} for c in range(Z.shape[1])] + [{v[a], v[b]} for a, b in pairs]
    Yn = Y / (Y.std(0) + 1e-12)
    folds = blocked_folds(len(Z))
    full = _ridge_cv_errors(F, Yn, lams, folds).min(0)
    S = np.zeros((D, D))
    for j in range(D):
        keep = [c for c, o in enumerate(owner) if j not in o]
        S[:, j] = np.log(_ridge_cv_errors(F[:, keep], Yn, lams, folds).min(0) / full)
    return S


def pcmci_parcorr(X, tau_max=3):
    """PCMCI+ with partial-correlation tests (Runge, UAI 2020); continuous |MCI statistic| max over lags."""
    from tigramite import data_processing as pp
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.parcorr import ParCorr
    p = PCMCI(dataframe=pp.DataFrame(X), cond_ind_test=ParCorr(), verbosity=0)
    r = p.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=0.01)
    V = np.abs(np.nan_to_num(r['val_matrix']))            # (j, i, tau): j(t-tau) -> i(t)
    return V.max(2).T


# Linear structural models
def varlingam(X, lags=1):
    """VARLiNGAM (Hyvarinen et al., JMLR 2010), continuous |B_0| + |B_1| (row = target)."""
    import lingam
    m = lingam.VARLiNGAM(lags=lags, criterion=None)
    m.fit(X)
    return np.abs(m.adjacency_matrices_).sum(0)


def dynotears(X, lam_w=0.2, lam_a=0.1, p=1, max_iter=50, h_tol=1e-8, rho_max=1e16):
    """DYNOTEARS (Pamfil et al., AISTATS 2020): X_t = X_t W + X_{t-1..t-p} A, acyclic W; continuous |W|+|A|."""
    T, d = X.shape
    Xt = X[p:]
    Xl = np.hstack([X[p - k:T - k] for k in range(1, p + 1)])
    n = len(Xt)
    pd = Xl.shape[1]

    def unpack(z):
        w = z[:2 * d * d].reshape(2, d, d); a = z[2 * d * d:].reshape(2, pd, d)
        return w[0] - w[1], a[0] - a[1]

    def obj(z, rho, alpha):
        W, A = unpack(z)
        R = Xt - Xt @ W - Xl @ A
        loss = 0.5 / n * (R ** 2).sum()
        E = scipy.linalg.expm(W * W)
        h = np.trace(E) - d
        f = loss + 0.5 * rho * h * h + alpha * h + lam_w * z[:2 * d * d].sum() + lam_a * z[2 * d * d:].sum()
        gW = -1.0 / n * Xt.T @ R + (rho * h + alpha) * E.T * W * 2
        gA = -1.0 / n * Xl.T @ R
        g = np.concatenate([np.stack([gW + lam_w, -gW + lam_w]).ravel(), np.stack([gA + lam_a, -gA + lam_a]).ravel()])
        return f, g

    bnds = []
    for s_ in range(2):
        for i in range(d):
            for j in range(d):
                bnds.append((0, 0) if i == j else (0, None))
    bnds += [(0, None)] * (2 * pd * d)
    z = np.zeros(2 * d * d + 2 * pd * d)
    rho, alpha, h = 1.0, 0.0, np.inf
    for _ in range(max_iter):
        while rho < rho_max:
            sol = minimize(obj, z, args=(rho, alpha), jac=True, method='L-BFGS-B', bounds=bnds)
            zn = sol.x
            Wn, _ = unpack(zn)
            hn = np.trace(scipy.linalg.expm(Wn * Wn)) - d
            if hn > 0.25 * h:
                rho *= 10
            else:
                break
        z, h = zn, hn
        alpha += rho * h
        if h <= h_tol or rho >= rho_max:
            break
    W, A = unpack(z)
    S = np.abs(W).T + sum(np.abs(A[k * d:(k + 1) * d]).T for k in range(p))
    return S


# State-space and attractor methods
def smap(X):
    """S-map local Jacobian (Deyle et al., Proc. R. Soc. B 2016), CV-selected theta."""
    Z, Y, v, l = delay_design(X, 0, 1)
    return smap_energy(Z, Y, v, X.shape[1])


def velocities(X):
    V = np.zeros_like(X)
    V[1:-1] = (X[2:] - X[:-2]) / 2.0
    V[0] = X[1] - X[0]; V[-1] = X[-1] - X[-2]
    return V


def llr_jacobian(X, h=0.2, n_eval=300, ridge=1e-3, seed=0):
    """Local-linear-regression Jacobian of the velocity field (RMS over the attractor)."""
    rng = np.random.default_rng(seed)
    V = velocities(X); T, D = X.shape
    idx = rng.choice(T, size=min(n_eval, T), replace=False); Js = []
    for t in idx:
        w = np.exp(-((X - X[t]) ** 2).sum(1) / (2 * h * h)); Z = np.hstack([np.ones((T, 1)), X - X[t]])
        A = (Z * w[:, None]).T @ Z + ridge * np.eye(D + 1); b = (Z * w[:, None]).T @ V
        Js.append(np.linalg.solve(A, b)[1:].T)
    return np.sqrt((np.array(Js) ** 2).mean(0))


def gauss_fdt(X, tau=5):
    """Gaussian fluctuation-dissipation linear response R(tau) = C(tau) C(0)^-1 (Baldovin et al., PRR 2020)."""
    Xc = X - X.mean(0); C0 = Xc.T @ Xc / len(X); Ct = Xc[tau:].T @ Xc[:-tau] / (len(X) - tau)
    return np.abs(Ct @ np.linalg.pinv(C0) - np.eye(X.shape[1]))


def stein_jacobian(X, sigma=0.2, n_eval=400, seed=0):
    """Score-function (Stein / Tweedie) Jacobian of the Nadaraya-Watson velocity field."""
    rng = np.random.default_rng(seed)
    V = velocities(X)
    idx = rng.choice(len(X), size=min(n_eval, len(X)), replace=False)
    Xe = X[idx] + sigma * rng.standard_normal(X[idx].shape)
    d2 = ((Xe[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    lw = -d2 / (2 * sigma ** 2); lw -= logsumexp(lw, axis=1, keepdims=True); W = np.exp(lw)
    mx = W @ X; mv = W @ V
    Evx = np.einsum('mk,ki,kj->mij', W, V, X)
    J = (Evx - mv[:, :, None] * mx[:, None, :]) / sigma ** 2
    return np.sqrt((J ** 2).mean(0))


def ccm(X, E=3, tau=2):
    """Convergent cross mapping (Sugihara et al., Science 2012): skill of estimating x_j from M_i -> edge j -> i."""
    T, D = X.shape; S = np.zeros((D, D)); off = (E - 1) * tau; n = T - off
    for i in range(D):
        M = np.stack([X[off - k * tau:off - k * tau + n, i] for k in range(E)], 1)
        tree = scipy.spatial.cKDTree(M)
        dn, nn = tree.query(M, E + 2)
        dn, nn = dn[:, 1:], nn[:, 1:]
        w = np.exp(-dn / (dn[:, :1] + 1e-12)); w /= w.sum(1, keepdims=True)
        for j in range(D):
            if i == j:
                continue
            y = X[off:, j]; yh = (w * y[nn]).sum(1)
            S[i, j] = np.corrcoef(y, yh)[0, 1]
    np.fill_diagonal(S, 0)
    return np.nan_to_num(S)


def _lag_select(x, theta=0.5, max_tau=50):
    x = x - x.mean(); ac = np.correlate(x, x, 'full')[len(x) - 1:]; ac = ac / (ac[0] + 1e-12)
    k = np.argmax(ac[:max_tau + 1] < theta)
    return int(k) if k > 0 else max_tau


def tsci(X, E=3, frac_train=0.8):
    """Tangent space causal inference (Butler et al., NeurIPS 2024), k-NN Jacobian version, continuous score.
    S[i, j] = mean cosine between the tangent vectors of M_j and those of M_i pushed forward to M_j."""
    T, D = X.shape
    taus = [_lag_select(X[:, i]) for i in range(D)]
    taus = [min(t, 20) for t in taus]
    off = (E - 1) * max(taus); n = T - off
    Ms = []; dMs = []
    for i in range(D):
        tau = taus[i]
        Ms.append(np.stack([X[off - k * tau:off - k * tau + n, i] for k in range(E)], 1))
        v = np.gradient(X[:, i])
        dMs.append(np.stack([v[off - k * tau:off - k * tau + n] for k in range(E)], 1))
    ntr = int(frac_train * n)
    S = np.zeros((D, D))
    for i in range(D):                   # effect i: its manifold should map onto the cause's manifold
        tree = scipy.spatial.cKDTree(Ms[i][:ntr])
        _, ids = tree.query(Ms[i][ntr:], 3 * E)
        for j in range(D):
            if i == j:
                continue
            cs = []
            for q, n_ in enumerate(range(ntr, n)):
                dx = Ms[i][ids[q]] - Ms[i][n_]; dy = Ms[j][ids[q]] - Ms[j][n_]
                J = np.linalg.lstsq(dx, dy, rcond=None)[0]
                pf = dMs[i][n_] @ J; tv = dMs[j][n_]
                cs.append(pf @ tv / np.sqrt((pf @ pf) * (tv @ tv) + 1e-16))
            S[i, j] = np.mean(cs)
    return S


BASELINES = {
    'VAR-Granger': var_granger,
    'PCMCI+ (ParCorr)': pcmci_parcorr,
    'VARLiNGAM': varlingam,
    'DYNOTEARS': dynotears,
    'Kernel Granger': kgc,
    'NG-RC Granger': ngrc_granger,
    'CCM': ccm,
    'TSCI': tsci,
    'S-map': smap,
    'LLR Jacobian': llr_jacobian,
    'Stein Jacobian': stein_jacobian,
    'Gaussian FDT': gauss_fdt,
}
