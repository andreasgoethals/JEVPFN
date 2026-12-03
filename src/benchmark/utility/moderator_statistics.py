"""Shared statistics for the Group B moderator analyses and B5 pooling.

* ``benjamini_hochberg``: step-up FDR q-values (NaN p-values are not counted); B4 applies it
  within the primary and the exploratory moderator families (`config/B/B4.yaml`).
* ``permutation_p``: two-sided permutation p-value of Spearman rho.
* ``dersimonian_laird``: random-effects pooling, used by `data_efficiency` over training-size
  draws, whose variance comes from independent draws.

The earlier B4 plan helpers (primary-moderator tests, partial Spearman and a
DerSimonian-Laird meta-analysis over datasets with five-fold variances) were removed on
3 December 2026. They read the retired `aggregate` gain schema and were never wired into the
B4 export; outer folds share training rows, so fold variances understate within-dataset
variance and the dataset-level random-effects weights and intervals would be too narrow.
"""

from __future__ import annotations

import numpy as np


def benjamini_hochberg(p_values) -> np.ndarray:
    """BH-adjusted q-values (monotone step-up); NaN p-values stay NaN and are not counted."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    m = len(finite)
    if not m:
        return q
    order = finite[np.argsort(p[finite], kind="stable")]
    ranked = p[order] * m / np.arange(1, m + 1)
    q[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    return q


def permutation_p(x, y, *, n_permutations: int, seed: int) -> float:
    """Two-sided permutation p-value of Spearman rho, (1 + #|rho*| >= |rho|) / (1 + B)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    observed = spearman_rows(x, y)[0]
    if not np.isfinite(observed) or n_permutations <= 0:
        return np.nan
    rng = np.random.default_rng(seed)
    shuffled = np.stack([x[rng.permutation(len(x))] for _ in range(n_permutations)])
    values = spearman_rows(shuffled, np.broadcast_to(y, shuffled.shape))
    extreme = np.sum(np.abs(values) >= abs(observed) - 1e-12)
    return float((1 + extreme) / (1 + n_permutations))


def dersimonian_laird(effects, variances, *, z: float = 1.959963984540054) -> dict:
    """Random-effects pooled mean (DerSimonian–Laird tau²) with a normal interval.

    Studies need a finite effect and a positive finite variance. Returns pooled estimate,
    standard error, interval, tau², I² (share of total variation from heterogeneity) and Q.
    """
    y, v = np.asarray(effects, float), np.asarray(variances, float)
    keep = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[keep], v[keep]
    k = len(y)
    out = {"k": k, "excluded": int((~keep).sum()), "pooled": np.nan, "se": np.nan,
           "ci_low": np.nan, "ci_high": np.nan, "tau2": np.nan, "i2": np.nan, "q": np.nan}
    if k < 2:
        out["status"] = "too_few_datasets"
        return out
    w = 1 / v
    fixed = np.sum(w * y) / np.sum(w)
    q = float(np.sum(w * (y - fixed) ** 2))
    c = np.sum(w) - np.sum(w**2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    w_star = 1 / (v + tau2)
    pooled = float(np.sum(w_star * y) / np.sum(w_star))
    se = float(np.sqrt(1 / np.sum(w_star)))
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    out.update(pooled=pooled, se=se, ci_low=pooled - z * se, ci_high=pooled + z * se,
               tau2=float(tau2), i2=float(i2), q=q, status="estimated")
    return out


def spearman_rows(x, y):
    """Spearman rho of each row pair (average ranks for ties); NaN for a constant row."""
    from scipy.stats import rankdata

    x, y = np.atleast_2d(x), np.atleast_2d(y)
    if x.shape[1] < 3:
        return np.full(x.shape[0], np.nan)
    rx, ry = rankdata(x, axis=1), rankdata(y, axis=1)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    scale = np.sqrt((rx**2).sum(axis=1) * (ry**2).sum(axis=1))
    return np.divide((rx * ry).sum(axis=1), scale, out=np.full(x.shape[0], np.nan),
                     where=scale > 0)


def bootstrap_spearman(x, y, *, n_boot, seed):
    """Spearman rho with a percentile bootstrap over paired units; ``(rho, low, high, defined)``."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = float(spearman_rows(x, y)[0]) if len(x) else np.nan
    low = high = np.nan
    defined = 0
    if np.isfinite(rho) and n_boot > 0:
        # Fixed seed per cell: moderators over the same units share resamples.
        draws = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
        values = spearman_rows(x[draws], y[draws])
        values = values[np.isfinite(values)]
        defined = len(values)
        if defined:
            low, high = (float(v) for v in np.percentile(values, [2.5, 97.5]))
    return rho, low, high, defined
