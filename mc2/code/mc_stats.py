"""
mc_stats.py  --  statistics for Motion Canonical round 2 (SAP_v1).

* Disease-clustered percentile bootstrap.
* Exact sign-flip permutation test over clusters (all 2^n sign vectors).
* Mixed-effects logistic regression with a random intercept per cluster,
  fitted by maximum likelihood with ADAPTIVE Gauss-Hermite quadrature (25
  nodes; the same estimator as lme4::glmer with nAGQ = 25). Data are collapsed to
  binomial cells, so a fit takes milliseconds and a 10,000-sample cluster
  bootstrap is practical.
* Quadratic weighted kappa, Cohen's kappa, Holm adjustment.
"""
from __future__ import annotations

import itertools
import numpy as np

STATS_VERSION = "mc2-stats-1.1.0"


# ---------------------------------------------------------------- bootstrap
def cluster_bootstrap(cluster_ids, stat_fn, B=10_000, seed=20260930):
    """stat_fn(list_of_cluster_ids_with_repeats) -> float.  Returns array of B stats."""
    rng = np.random.default_rng(seed)
    ids = np.asarray(sorted(set(cluster_ids)))
    out = np.empty(B)
    for b in range(B):
        out[b] = stat_fn(rng.choice(ids, size=len(ids), replace=True))
    return out


def pct_ci(samples, level=0.95):
    a = (1 - level) / 2
    s = np.asarray(samples)
    s = s[np.isfinite(s)]
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))


def boot_p_two_sided(samples, null=0.0):
    s = np.asarray(samples)
    s = s[np.isfinite(s)]
    lo, hi = np.mean(s <= null), np.mean(s >= null)
    return float(min(1.0, max(2 * min(lo, hi), 1 / len(s))))


# ---------------------------------------------------------------- permutation
def sign_flip_exact(diffs):
    """Two-sided exact sign-flip test on per-cluster differences (mean statistic)."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n > 22:
        raise ValueError("exact enumeration only for n <= 22 clusters")
    signs = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    null = (signs * d).mean(axis=1)
    obs = d.mean()
    return float(np.mean(np.abs(null) >= abs(obs) - 1e-12)), float(obs)


def holm(pvals: dict):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ---------------------------------------------------------------- GLMM
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(25)


def _cluster_modes(eta0, s, n, cl, J, sigma, iters=30):
    """Posterior mode and curvature scale of each cluster's random intercept (Newton)."""
    b = np.zeros(J)
    for _ in range(iters):
        mu = 1.0 / (1.0 + np.exp(-(eta0 + b[cl])))
        g = np.bincount(cl, s - n * mu, J) - b / sigma ** 2
        h = -np.bincount(cl, n * mu * (1 - mu), J) - 1 / sigma ** 2
        step = g / h
        b = b - step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = 1.0 / (1.0 + np.exp(-(eta0 + b[cl])))
    h = -np.bincount(cl, n * mu * (1 - mu), J) - 1 / sigma ** 2
    return b, 1.0 / np.sqrt(-h)


def _negll_grad(theta, X, s, n, cl, J, nodes=None):
    """Adaptive Gauss-Hermite (as lme4 nAGQ > 1): nodes re-centred on each cluster's
    posterior mode.  The gradient is exact for the quadrature rule at the current node
    placement, which is accurate because the rule is centred where the mass is."""
    zx, zw = (_GH_X, _GH_W) if nodes is None else nodes
    beta, tau = theta[:-1], theta[-1]
    sig = np.exp(tau)
    eta0 = X @ beta
    bhat, sc = _cluster_modes(eta0, s, n, cl, J, sig)
    bq = bhat[:, None] + np.sqrt(2.0) * sc[:, None] * zx[None, :]    # J x Q
    eta = eta0[:, None] + bq[cl]                                     # C x Q
    ll_c = s[:, None] * eta - n[:, None] * np.logaddexp(0.0, eta)
    ll_jq = np.zeros((J, len(zx)))
    np.add.at(ll_jq, cl, ll_c)
    logprior = -0.5 * np.log(2 * np.pi) - tau - bq ** 2 / (2 * sig ** 2)
    a = ll_jq + logprior + np.log(np.sqrt(2.0) * sc)[:, None] + (np.log(zw) + zx ** 2)[None, :]
    amax = a.max(axis=1, keepdims=True)
    lse = amax[:, 0] + np.log(np.exp(a - amax).sum(axis=1))
    p = np.exp(a - lse[:, None])
    mu = 1.0 / (1.0 + np.exp(-eta))
    w = p[cl] * (s[:, None] - n[:, None] * mu)
    g_beta = X.T @ w.sum(axis=1)
    g_tau = float((p * (-1.0 + bq ** 2 / sig ** 2)).sum())
    return -lse.sum(), -np.append(g_beta, g_tau)


def glmm_fit(X, s, n, cluster, init=None, maxiter=500):
    """Binomial GLMM, random intercept per cluster, adaptive Gauss-Hermite (25 nodes).
    X: cells x p (include intercept).  s, n: successes and trials per cell."""
    from scipy.optimize import minimize
    X = np.asarray(X, float); s = np.asarray(s, float); n = np.asarray(n, float)
    cl = np.asarray(cluster, int); J = int(cl.max()) + 1
    if init is None:
        init = np.append(np.zeros(X.shape[1]), np.log(0.5))
    r = minimize(_negll_grad, init, args=(X, s, n, cl, J), jac=True, method="L-BFGS-B",
                 options={"maxiter": maxiter, "gtol": 1e-6},
                 bounds=[(None, None)] * X.shape[1] + [(np.log(1e-4), np.log(20))])
    return {"beta": r.x[:-1], "sigma": float(np.exp(r.x[-1])), "loglik": float(-r.fun),
            "converged": bool(r.success), "theta": r.x}


# ---------------------------------------------------------------- agreement
def qwk(y_true, y_pred, k=5):
    y_true = np.asarray(y_true, int); y_pred = np.asarray(y_pred, int)
    O = np.zeros((k, k))
    np.add.at(O, (y_true, y_pred), 1)
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum()) if (W * E).sum() > 0 else float("nan")


def cohen_kappa(a, b):
    a = np.asarray(a); b = np.asarray(b)
    cats = sorted(set(a) | set(b))
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def ece(conf, correct, bins=10):
    conf = np.clip(np.asarray(conf, float), 0, 1); correct = np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(tot)
