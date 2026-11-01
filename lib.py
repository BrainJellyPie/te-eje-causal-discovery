"""Core estimators of the target-embedded estimator of Jacobian energy (TE-EJE) and of its components.

Conventions
-----------
X : (T, D) standardized multivariate series of one trajectory.
Score matrices S are (D, D) with S[i, j] = evidence for the edge j -> i (row = target, column = source).
"""
import numpy as np
from scipy.stats import rankdata

# Utilities

def rk(S):
    """Rank-normalise a score matrix to (0, 1]."""
    S = np.nan_to_num(np.asarray(S, float))
    return rankdata(S.ravel()).reshape(S.shape) / S.size


def blocked_folds(n, k=5, gap=10):
    fs = np.array_split(np.arange(n), k)
    out = []
    for f in fs:
        tr = np.setdiff1d(np.arange(n), np.arange(max(0, f[0] - gap), min(n, f[-1] + gap + 1)))
        out.append((tr, f))
    return out


def delay_design(X, m, tau, h=1, own_only=False):
    """Multivariate delay design.

    Rows t = m*tau .. T-1-h.  Z blocks: k = 0..m  ->  x(t - k*tau)  (all D variables, block-major).
    Y = (x(t+h) - x(t)) / h.
    Returns Z (n, D(m+1)), Y (n, D), block index arrays: var_of_col (n_cols,), lag_of_col (n_cols,).
    """
    T, D = X.shape
    off = m * tau
    rows = np.arange(off, T - h)
    Z = np.hstack([X[rows - k * tau] for k in range(m + 1)])
    Y = (X[rows + h] - X[rows]) / h
    var_of_col = np.tile(np.arange(D), m + 1)
    lag_of_col = np.repeat(np.arange(m + 1), D)
    return Z, Y, var_of_col, lag_of_col


# Multi-output ridge with per-target hyper-parameter selection (fast CV through one eigh per fold)

def _ridge_cv_errors(F, Y, lams, folds):
    """CV squared error for each (lam, target).  F (n, K), Y (n, D)."""
    err = np.zeros((len(lams), Y.shape[1]))
    for tr, te in folds:
        Ft = F[tr]
        s, U = np.linalg.eigh(Ft.T @ Ft)
        s = np.clip(s, 0, None)
        c = U.T @ (Ft.T @ Y[tr])                      # (K, D)
        FU = F[te] @ U                                # (n_te, K)
        for a, lam in enumerate(lams):
            W = c / (s + lam * len(tr))[:, None]
            err[a] += ((FU @ W - Y[te]) ** 2).sum(0)
    return err


def rff_features(Z, gamma, nf, seed):
    rng = np.random.default_rng(seed)
    E0 = rng.standard_normal((Z.shape[1], nf))
    b = rng.uniform(0, 2 * np.pi, nf)
    Om = E0 * np.sqrt(2 * gamma)
    A = Z @ Om + b
    return np.cos(A), -np.sin(A), Om


def rff_jacobian_energy(Z, Y, var_of_col, lag_of_col, D, nf=300, gams=(0.02, 0.05, 0.2, 0.5),
                        lams=(1e-4, 1e-3, 1e-2, 1e-1), seed=0, gap=10, lag_weights=None, return_cv=False):
    """Global RFF drift on the embedded state and its Jacobian energy.

    E[i, j] = sqrt( mean_t  sum_k w_k (d F_i / d x_j(t - k tau))^2 ) / std(Y_i)
    lag_weights: weights w_k over delay copies (default: all ones).
    """
    n = len(Z)
    folds = blocked_folds(n, gap=gap)
    sy = Y.std(0) + 1e-12
    Yn = Y / sy
    best_err = np.full(Y.shape[1], np.inf)
    best_cfg = [None] * Y.shape[1]
    cache = {}
    for g in gams:
        F, dS, Om = rff_features(Z, g, nf, seed)
        cache[g] = (F, dS, Om)
        err = _ridge_cv_errors(F, Yn, lams, folds)
        for i in range(Y.shape[1]):
            a = int(np.argmin(err[:, i]))
            if err[a, i] < best_err[i]:
                best_err[i] = err[a, i]
                best_cfg[i] = (g, lams[a])
    nlag = lag_of_col.max() + 1
    lw = np.ones(nlag) if lag_weights is None else np.asarray(lag_weights, float)
    E = np.zeros((Y.shape[1], D))
    for g in set(c[0] for c in best_cfg):
        F, dS, Om = cache[g]
        tg = [i for i in range(Y.shape[1]) if best_cfg[i][0] == g]
        s, U = np.linalg.eigh(F.T @ F)
        s = np.clip(s, 0, None)
        c = U.T @ (F.T @ Yn[:, tg])
        W = np.zeros((F.shape[1], len(tg)))
        for q, i in enumerate(tg):
            W[:, q] = U @ (c[:, q] / (s + best_cfg[i][1] * n))
        for col in range(Z.shape[1]):
            j = var_of_col[col]
            G = (dS * Om[col]) @ W                    # (n, |tg|)  dF_i / dz_col
            E[tg, j] += lw[lag_of_col[col]] * (G ** 2).mean(0)
    E = np.sqrt(E)
    if return_cv:
        return E, best_err / n, best_cfg
    return E


def source_innovations(Z, var_of_col, D):
    """eps_j = z_j-block minus its linear projection on all other columns (unique part of source j)."""
    n = len(Z)
    out = {}
    for j in range(D):
        cj = np.where(var_of_col == j)[0]
        co = np.where(var_of_col != j)[0]
        Zo = np.hstack([np.ones((n, 1)), Z[:, co]])
        B = np.linalg.lstsq(Zo, Z[:, cj], rcond=None)[0]
        out[j] = (cj, Z[:, cj] - Zo @ B)
    return out


def rff_energy_family(Z, Y, var_of_col, lag_of_col, D, nf=300, gams=(0.02, 0.05, 0.2, 0.5),
                      lams=(1e-4, 1e-3, 1e-2, 1e-1), seed=0, gap=10, use_lags=None, wald=False):
    """One RFF fit, several read-outs.

    raw  : sqrt(E_t sum_k (dF_i/dz_jk)^2) / std(Y_i)                 (Jacobian energy)
    cond : E_t[(grad_{z_j} F_i . eps_j)^2] / s_i^2                    (innovation-weighted, studentised)
    s2   : residual variance of target i (in-sample, df-corrected), cv: CV error per target
    """
    n = len(Z)
    folds = blocked_folds(n, gap=gap)
    sy = Y.std(0) + 1e-12
    Yn = Y / sy
    Dt = Y.shape[1]
    best_err = np.full(Dt, np.inf)
    best_cfg = [None] * Dt
    cache = {}
    for g in gams:
        F, dS, Om = rff_features(Z, g, nf, seed)
        cache[g] = (F, dS, Om)
        err = _ridge_cv_errors(F, Yn, lams, folds)
        for i in range(Dt):
            a = int(np.argmin(err[:, i]))
            if err[a, i] < best_err[i]:
                best_err[i] = err[a, i]
                best_cfg[i] = (g, lams[a])
    used = np.ones(Z.shape[1], bool) if use_lags is None else np.isin(lag_of_col, list(use_lags))
    inn = source_innovations(Z, np.where(used, var_of_col, -1), D)
    raw = np.zeros((Dt, D)); cond = np.zeros((Dt, D)); s2 = np.zeros(Dt); wz = np.zeros((Dt, D))
    for g in set(c[0] for c in best_cfg):
        F, dS, Om = cache[g]
        tg = [i for i in range(Dt) if best_cfg[i][0] == g]
        s, U = np.linalg.eigh(F.T @ F)
        s = np.clip(s, 0, None)
        c = U.T @ (F.T @ Yn[:, tg])
        W = np.zeros((F.shape[1], len(tg)))
        for q, i in enumerate(tg):
            shrink = s / (s + best_cfg[i][1] * n)
            W[:, q] = U @ (c[:, q] / (s + best_cfg[i][1] * n))
            R = Yn[:, i] - F @ W[:, q]
            s2[i] = (R ** 2).sum() / max(n - shrink.sum(), 1.0)
        Gcol = {}
        for col in np.where(used)[0]:
            Gcol[col] = (dS * Om[col]) @ W            # (n, |tg|)
            raw[tg, var_of_col[col]] += (Gcol[col] ** 2).mean(0)
        for j in range(D):
            cj, ej = inn[j]
            proj = sum(Gcol[cc] * ej[:, [q]] for q, cc in enumerate(cj))
            cond[tg, j] = (proj ** 2).mean(0)
        if wald:
            # Wald standardisation of the energy  E = w' G_j w  under H0: d_j F_i = 0  (w ~ N(., s^2 Sigma))
            for j in range(D):
                cols = [c for c in np.where(used)[0] if var_of_col[c] == j]
                Gj = sum((dS * Om[c]).T @ (dS * Om[c]) for c in cols) / n
                M = U.T @ Gj @ U
                for q, i in enumerate(tg):
                    dd = s / (s + best_cfg[i][1] * n) ** 2
                    t1 = (np.diag(M) * dd).sum()
                    t2 = ((M ** 2) * np.outer(dd, dd)).sum()
                    E = W[:, q] @ Gj @ W[:, q]
                    wz[i, j] = (E - s2[i] * t1) / (s2[i] * np.sqrt(2 * t2) + 1e-300)
    raw = np.sqrt(raw)
    cond = cond / (s2[:, None] + 1e-12)
    return dict(raw=raw, cond=cond, s2=s2, cv=best_err / n, wald=wz)


def kernel_granger(Z, Y, var_of_col, D, nf=300, gams=(0.02, 0.05, 0.2, 0.5), lams=(1e-4, 1e-3, 1e-2, 1e-1),
                   seed=0, gap=10):
    """Nonlinear (RFF-kernel) Granger index: log CV-error ratio when all copies of source j are removed."""
    n = len(Z)
    folds = blocked_folds(n, gap=gap)
    Yn = Y / (Y.std(0) + 1e-12)

    def cv_best(Zs):
        best = np.full(Y.shape[1], np.inf)
        for g in gams:
            F = rff_features(Zs, g, nf, seed)[0]
            best = np.minimum(best, _ridge_cv_errors(F, Yn, lams, folds).min(0))
        return best

    full = cv_best(Z)
    S = np.zeros((Y.shape[1], D))
    for j in range(D):
        S[:, j] = np.log(cv_best(Z[:, var_of_col != j]) / full)
    return S


def linear_wald(Z, Y, var_of_col, D, ridge=1e-8):
    """Linear (Granger-type) F statistic for dropping all copies of source j from the regression of Y_i.
    Exactly the multivariate Granger F-test when Z holds lags of all variables."""
    n, K = Z.shape
    Zc = np.hstack([np.ones((n, 1)), Z])
    beta = np.linalg.lstsq(Zc, Y, rcond=None)[0]
    rss_f = ((Y - Zc @ beta) ** 2).sum(0)
    S = np.zeros((Y.shape[1], D))
    for j in range(D):
        keep = np.r_[0, 1 + np.where(var_of_col != j)[0]]
        q = (var_of_col == j).sum()
        Zr = Zc[:, keep]
        br = np.linalg.lstsq(Zr, Y, rcond=None)[0]
        rss_r = ((Y - Zr @ br) ** 2).sum(0)
        S[:, j] = ((rss_r - rss_f) / q) / (rss_f / max(n - Zc.shape[1], 1))
    return S


# Local (S-map) Jacobian energy

def smap_energy(Z, Y, var_of_col, D, thetas=(0.5, 1, 2, 4, 8), neval=300, ncv=150, excl=10, seed=0):
    """Locally weighted linear fits (S-map) of the embedded drift; returns the RMS local Jacobian energy
    aggregated over the delay copies of each source."""
    n = len(Z)
    sy = Y.std(0) + 1e-12
    rng = np.random.default_rng(seed)
    d_all = None
    cvp = rng.choice(n, size=min(ncv, n), replace=False)
    best = (np.inf, None)
    Zc1 = np.hstack([np.ones((n, 1)), Z])

    def local(t, th, mask=None):
        dd = np.sqrt(((Z - Z[t]) ** 2).sum(1))
        ref = dd[mask].mean() if mask is not None else dd.mean()
        w = np.exp(-th * dd / (ref + 1e-12))
        if mask is not None:
            w = w * mask
        sw = np.sqrt(w)[:, None]
        Zl = np.hstack([np.ones((n, 1)), Z - Z[t]]) * sw
        return np.linalg.lstsq(Zl, Y * sw, rcond=1e-6)[0]

    for th in thetas:
        e = 0.0
        for t in cvp:
            msk = np.abs(np.arange(n) - t) > excl
            B = local(t, th, msk)
            e += (((B[0] - Y[t]) / sy) ** 2).sum()
        if e < best[0]:
            best = (e, th)
    th = best[1]
    idx = rng.choice(n, size=min(neval, n), replace=False)
    E = np.zeros((Y.shape[1], D))
    for t in idx:
        B = local(t, th)[1:]                          # (K, D_targets)
        for col in range(Z.shape[1]):
            if var_of_col[col] >= 0:
                E[:, var_of_col[col]] += B[col] ** 2
    return np.sqrt(E / len(idx)) / sy[:, None]


# Target-embedded drift model (nonlinear component of TE-EJE)

def te_design(X, i, m=2, tau=8, h=1, src_lags=0):
    """Design for target i: all variables at t (and optionally src_lags extra lags of every source at
    spacing tau) + the target's own delays x_i(t - k tau), k = 1..m."""
    T, D = X.shape
    off = max(m, src_lags) * tau
    rows = np.arange(off, T - h)
    blocks = [X[rows]] + [X[rows - k * tau] for k in range(1, src_lags + 1)]
    own = [X[rows - k * tau, i:i + 1] for k in range(src_lags + 1, m + 1)]
    Z = np.hstack(blocks + own)
    Y = (X[rows + h, i] - X[rows, i]) / h
    v = np.r_[np.tile(np.arange(D), src_lags + 1), [i] * len(own)]
    l = np.r_[np.repeat(np.arange(src_lags + 1), D), np.arange(src_lags + 1, m + 1)[:len(own)]]
    return Z, Y, v, l


def pl_rff_jacobian(Z, y, var_of_col, lag_of_col, D, nf=300, gams=(0.02, 0.05, 0.2, 0.5),
                    lams=(1e-4, 1e-3, 1e-2, 1e-1), lin_scale=30.0, seed=0, gap=10, use_lags=(0,)):
    """Partially linear RFF drift  F(z) = a'z + w'phi(z)  fitted by ridge (linear block penalised lin_scale^2
    times less), hyper-parameters by blocked CV.  Returns the Jacobian energy of F w.r.t. each source
    (only the delay copies listed in use_lags), and the normalised CV error.
    lin_scale = 0 gives the pure RFF drift."""
    n = len(Z)
    folds = blocked_folds(n, gap=gap)
    sy = y.std() + 1e-12
    yn = (y / sy)[:, None]
    Zc = Z - Z.mean(0)
    best = (np.inf, None)
    feats = {}
    for g in gams:
        Fr, dS, Om = rff_features(Z, g, nf, seed)
        F = np.hstack([Fr, lin_scale * Zc]) if lin_scale > 0 else Fr
        feats[g] = (F, dS, Om)
        err = _ridge_cv_errors(F, yn, lams, folds)[:, 0]
        a = int(np.argmin(err))
        if err[a] < best[0]:
            best = (err[a], (g, lams[a]))
    g, lam = best[1]
    F, dS, Om = feats[g]
    w = np.linalg.solve(F.T @ F + lam * n * np.eye(F.shape[1]), F.T @ yn)[:, 0]
    wr = w[:nf]; wl = w[nf:] * lin_scale if lin_scale > 0 else np.zeros(Z.shape[1])
    E = np.zeros(D)
    lin_part = np.zeros(D); nl_part = np.zeros(D)
    for col in range(Z.shape[1]):
        if use_lags is not None and lag_of_col[col] not in use_lags:
            continue
        gnl = (dS * Om[col]) @ wr
        gc = gnl + wl[col]
        E[var_of_col[col]] += (gc ** 2).mean()
        lin_part[var_of_col[col]] += wl[col] ** 2
        nl_part[var_of_col[col]] += (gnl ** 2).mean()
    return np.sqrt(E), best[0] / n, dict(g=g, lam=lam, lin=np.sqrt(lin_part), nl=np.sqrt(nl_part))


def te_eje(X, m=2, tau=8, lin_scale=30.0, src_lags=0, use_lags=(0,), **kw):
    """Target-embedded Jacobian energy matrix S[i, j] (rows = targets) and per-target CV errors."""
    T, D = X.shape
    S = np.zeros((D, D)); cv = np.zeros(D)
    for i in range(D):
        Z, y, v, l = te_design(X, i, m=m, tau=tau, src_lags=src_lags)
        S[i], cv[i], _ = pl_rff_jacobian(Z, y, v, l, D, lin_scale=lin_scale, use_lags=use_lags, **kw)
    return S, cv
