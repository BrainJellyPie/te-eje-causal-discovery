"""TE-EJE: target-embedded estimator of Jacobian energy.

Final estimator (settings chosen on the validation split):
  nonlinear component : random-feature ridge model of Delta x_i(t) on (x(t), x_i(t-tau), x_i(t-2tau)), tau=8,
                        scored by the Jacobian energy S^nl_ij = sqrt(mean_t (d F_i / d x_j(t))^2)
  linear component    : Granger F (Wald) statistic of a linear model on 5 lags
  per-target shares   : rho_ij = S_ij / sum_l S_il
  rank fusion         : S_hat = w r(rho^nl) + r(rho^lin), w = 2
"""
import numpy as np
from scipy.stats import rankdata
from lib import te_eje, delay_design, linear_wald, rff_energy_family, blocked_folds, _ridge_cv_errors

W_GLOB, W_LIN = 2.0, 1.0


def share(S):
    S = np.maximum(np.nan_to_num(np.asarray(S, float)), 0)
    return S / (S.sum(-1, keepdims=True) + 1e-12)


def rank01(S):
    return rankdata(np.asarray(S).ravel()).reshape(np.shape(S)) / np.size(S)


def fuse(S_glob, S_lin, w_glob=W_GLOB, w_lin=W_LIN, use_share=True):
    f = share if use_share else (lambda s: np.nan_to_num(s))
    return w_glob * rank01(f(S_glob)) + w_lin * rank01(f(S_lin))


def components(x, tau=8, m=2):
    """All component matrices needed for TE-EJE and its modified versions."""
    D = x.shape[1]
    o = {}
    o['TE'], o['TE_cv'] = te_eje(x, m=m, tau=tau, lin_scale=0.0)          # nonlinear component
    Z, Y, v, l = delay_design(x, 4, 1)
    o['WALD'] = linear_wald(Z, Y, v, D)                                   # linear component
    F = np.hstack([np.ones((len(Z), 1)), Z])
    o['LIN5_cv'] = _ridge_cv_errors(F, Y / (Y.std(0) + 1e-12), (1e-6, 1e-4, 1e-2), blocked_folds(len(Z))).min(0) / len(Z)
    Z, Y, v, l = delay_design(x, 0, 1)
    r = rff_energy_family(Z, Y, v, l, D)                                  # Jacobian energy without target delays
    o['EJE_state'] = r['raw']; o['EJE_state_cv'] = r['cv']
    return o


def te_eje_score(x):
    o = components(x)
    return fuse(o['TE'], o['WALD'])
