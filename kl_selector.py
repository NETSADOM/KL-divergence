"""Symmetric KL-divergence feature selector (numpy and pandas only).

Core: estimate_distributions, symmetric_kl, rank_features.
Extensions: multi-class targets, permutation_test, drift_report.
"""

from __future__ import annotations

import functools
import itertools
import numbers
import warnings

import numpy as np
import pandas as pd

__all__ = [
    "DEFAULT_EPS",
    "bin_edges",
    "estimate_distributions",
    "kl_divergence",
    "symmetric_kl",
    "jensen_shannon",
    "rank_features",
    "noise_floor",
    "drop_redundant",
    "permutation_test",
    "drift_report",
]

DEFAULT_EPS = 1e-3
_STRATEGIES = ("quantile", "uniform")


def _as_2d_float(X) -> tuple[np.ndarray, pd.Index]:
    """X as float64 (n_samples, n_features) plus its column labels."""
    if isinstance(X, pd.DataFrame):
        names = X.columns
        if not names.is_unique:
            raise ValueError("X has duplicate column names")
        arr = X.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        names = None
    if arr.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {arr.shape}")
    if names is None:
        names = pd.Index([f"x{j}" for j in range(arr.shape[1])])
    return arr, names


def _encode_target(y, n_samples: int, max_classes: int | None = None):
    """Target as class codes 0..K-1 (sorted labels) plus the labels."""
    if isinstance(y, (pd.Series, pd.DataFrame)):
        y = y.to_numpy()
    y = np.asarray(y).ravel()
    if y.shape[0] != n_samples:
        raise ValueError(
            f"target has {y.shape[0]} rows, features have {n_samples}")
    classes = pd.unique(y)
    if pd.isna(classes).any():
        raise ValueError("target contains missing values")
    if max_classes == 2 and classes.size != 2:
        raise ValueError(
            f"target must have exactly 2 classes, found {classes.size}")
    if classes.size < 2:
        raise ValueError(
            f"target must have at least 2 classes, found {classes.size}")
    try:
        classes = np.sort(classes)
    except TypeError as err:
        raise ValueError(
            f"the class labels cannot be ordered: {list(classes)}") from err
    codes = np.searchsorted(classes, y)
    smallest = int(np.bincount(codes, minlength=classes.size).min())
    if smallest < 2:
        warnings.warn(f"the smallest class has only {smallest} sample(s); "
                      "its histogram, and every score, is meaningless",
                      stacklevel=3)
    return codes, classes


def _binary_target(y, n_samples: int) -> np.ndarray:
    """Encode a two-class target as a boolean mask (True = higher label)."""
    codes, _ = _encode_target(y, n_samples, max_classes=2)
    return codes == 1


def _check_int(value, name: str, minimum: int = 1) -> int:
    """Accept an integer (also 2.0); reject bools, strings and fractions."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) \
            or int(value) != value or value < minimum:
        raise ValueError(
            f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _check_args(n_bins, strategy: str, eps: float) -> int:
    n_bins = _check_int(n_bins, "n_bins")
    if strategy not in _STRATEGIES:
        raise ValueError(f"strategy must be one of {_STRATEGIES}")
    if not (np.isfinite(eps) and eps > 0):
        raise ValueError(
            "eps must be finite and > 0 (it is what keeps the log finite)")
    return n_bins


def _sort_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort rows in place, non-finite values last; return rows and finite
    counts."""
    finite = np.isfinite(rows)
    n_finite = finite.sum(axis=1)
    if not finite.all():
        rows[~finite] = np.nan
    rows.sort(axis=1)
    return rows, n_finite


def _edges_from_sorted(srt, n_finite, n_bins, strategy) -> np.ndarray:
    """Shared edges, shape (n_bins + 1, d), from pooled sorted rows (d, n)."""
    d = srt.shape[0]
    rows = np.arange(d)
    last = np.maximum(n_finite - 1, 0)
    if strategy == "quantile":
        h = np.linspace(0.0, 1.0, n_bins + 1)[:, None] * last
        below = np.floor(h).astype(np.intp)
        above = np.minimum(below + 1, last)
        lo_v, hi_v = srt[rows, below], srt[rows, above]
        edges = lo_v + (h - below) * (hi_v - lo_v)
    else:
        lo, hi = srt[:, 0], srt[rows, last]
        edges = np.linspace(lo, hi, n_bins + 1, axis=0)
    edges = np.where(n_finite > 0, edges, 0.0)
    return np.maximum.accumulate(edges, axis=0)


def bin_edges(X, n_bins: int = 10, strategy: str = "quantile") -> np.ndarray:
    """Shared quantile or equal-width edges from the pooled data, shape
    (n_bins + 1, d)."""
    n_bins = _check_args(n_bins, strategy, 1.0)
    arr, _ = _as_2d_float(X)
    srt, n_finite = _sort_rows(np.array(arr.T, dtype=np.float64, order="C"))
    return _edges_from_sorted(srt, n_finite, n_bins, strategy)


def _count_below(srt: np.ndarray, n_finite: np.ndarray,
                 targets: np.ndarray) -> np.ndarray:
    """Vectorized searchsorted(row, t, side='left') over many sorted rows."""
    m = srt.shape[1]
    lo = np.zeros(targets.shape, dtype=np.intp)
    hi = np.broadcast_to(n_finite[:, None], targets.shape).astype(np.intp)
    for _ in range(int(m).bit_length() + 1):
        active = lo < hi
        if not active.any():
            break
        mid = (lo + hi) >> 1
        mid_val = np.take_along_axis(srt, np.minimum(mid, m - 1), axis=1)
        go_right = active & (mid_val < targets)
        lo = np.where(go_right, mid + 1, lo)
        hi = np.where(active & ~go_right, mid, hi)
    return lo


def _class_counts(block: np.ndarray, codes: np.ndarray, n_classes: int,
                  n_bins: int, strategy: str):
    """Class histograms on shared edges: counts (K, d, n_bins) and edges
    (n_bins + 1, d)."""
    order = np.argsort(codes, kind="stable")
    bounds = np.concatenate(
        [[0], np.cumsum(np.bincount(codes, minlength=n_classes))])
    rows = np.take(block.T, order, axis=1)
    segs = [_sort_rows(rows[:, a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
    n_fin = sum(c for _, c in segs)

    if strategy == "quantile":
        pooled = np.sort(rows, axis=1, kind="stable")
        edges = _edges_from_sorted(pooled, n_fin, n_bins, strategy)
        del pooled
    else:
        lo = functools.reduce(np.fmin, (s[:, 0] for s, _ in segs))
        hi = functools.reduce(
            np.fmax, (s[np.arange(len(s)), np.maximum(c - 1, 0)]
                      for s, c in segs))
        ok = n_fin > 0
        lo, hi = np.where(ok, lo, 0.0), np.where(ok, hi, 0.0)
        edges = np.linspace(lo, hi, n_bins + 1, axis=0)
        edges = np.maximum.accumulate(edges, axis=0)

    inner = np.ascontiguousarray(edges[1:-1].T)
    counts = []
    for srt, n_c in segs:
        below = _count_below(srt, n_c, inner)
        zero = np.zeros((srt.shape[0], 1), np.intp)
        cum = np.concatenate([zero, below, n_c[:, None]], axis=1)
        counts.append(np.diff(cum, axis=1).astype(np.float64))
    return np.stack(counts), edges


def _smooth(counts: np.ndarray, eps: float) -> np.ndarray:
    """Counts -> PMF -> smoothed PMF, row-wise: (P + eps) / sum(P + eps)."""
    totals = counts.sum(axis=-1, keepdims=True)
    pmf = np.divide(counts, totals, out=np.zeros_like(counts),
                    where=totals > 0)
    pmf = pmf + eps
    return pmf / pmf.sum(axis=-1, keepdims=True)


def _pmf(counts: np.ndarray) -> np.ndarray:
    """Counts -> unsmoothed PMF (an all-zero row stays all zero)."""
    totals = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts),
                     where=totals > 0)


def kl_divergence(p, q) -> np.ndarray:
    """D_KL(P || Q) in nats on the last axis; inf if Q(i) = 0 < P(i)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(p / q), 0.0)
    return terms.sum(axis=-1)


def symmetric_kl(p, q) -> np.ndarray:
    """D_KL(P||Q) + D_KL(Q||P) = sum (P - Q)(log P - log Q), on the last axis.

    Raises ValueError if a bin is zero in only one distribution (smooth
    first)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(
            f"p and q must have the same shape, got {p.shape} vs {q.shape}")
    if (p < 0).any() or (q < 0).any():
        raise ValueError("p and q must be non-negative")
    both_zero = (p == 0) & (q == 0)
    if ((p == 0) != (q == 0)).any():
        raise ValueError("a bin is zero in only one distribution (divergence "
                         "is infinite); smooth p and q first")
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = (p - q) * (np.log(p) - np.log(q))
    return np.where(both_zero, 0.0, terms).sum(axis=-1)


def jensen_shannon(p, q) -> np.ndarray:
    """Jensen-Shannon divergence in nats; finite without smoothing, at most
    ln 2."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def estimate_distributions(feature, target, n_bins: int = 10, *,
                           strategy: str = "quantile",
                           eps: float = DEFAULT_EPS,
                           return_edges: bool = False):
    """Smoothed class PMFs (P, Q) of one feature on shared bins.

    P is the lower class label, Q the higher. Optionally also returns the
    edges."""
    n_bins = _check_args(n_bins, strategy, eps)
    if isinstance(feature, pd.Series):
        feature = feature.to_numpy(dtype=np.float64, na_value=np.nan)
    arr = np.asarray(feature, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("feature must be 1-D; use rank_features for a matrix")
    arr = arr[:, None]
    is_q = _binary_target(target, arr.shape[0])
    counts, edges = _class_counts(arr, is_q.astype(np.intp), 2, n_bins,
                                  strategy)
    P, Q = _smooth(counts[0], eps)[0], _smooth(counts[1], eps)[0]
    return (P, Q, edges[:, 0]) if return_edges else (P, Q)


def _score_counts(counts: np.ndarray, eps: float, divergence: str):
    """Scores and empty-bin mass from counts (K, d, n_bins), averaged over
    class pairs."""
    k = counts.shape[0]
    raw = _pmf(counts)
    smooth = _smooth(counts, eps) if divergence == "symmetric_kl" else None
    empty = counts == 0
    scores = np.zeros(counts.shape[1])
    empty_mass = np.zeros(counts.shape[1])
    pairs = list(itertools.combinations(range(k), 2))
    for a, b in pairs:
        empty_mass += ((raw[a] * empty[b]).sum(-1)
                       + (raw[b] * empty[a]).sum(-1))
        if smooth is not None:
            scores += symmetric_kl(smooth[a], smooth[b])
        else:
            scores += jensen_shannon(raw[a], raw[b])
    return scores / len(pairs), empty_mass / len(pairs)


def _check_divergence(divergence: str) -> None:
    if divergence not in ("symmetric_kl", "jensen_shannon"):
        raise ValueError(
            "divergence must be 'symmetric_kl' or 'jensen_shannon'")


def rank_features(X, y, n_bins: int = 10, *, strategy: str = "quantile",
                  eps: float = DEFAULT_EPS, chunk_size: int = 256,
                  divergence: str = "symmetric_kl") -> pd.DataFrame:
    """Score every feature by symmetric KL between the classes and rank them.

    With K > 2 classes the score is the mean over class pairs. Returns columns
    score, rank and empty_bin_mass, sorted by rank."""
    n_bins = _check_args(n_bins, strategy, eps)
    chunk_size = _check_int(chunk_size, "chunk_size")
    _check_divergence(divergence)
    arr, names = _as_2d_float(X)
    codes, classes = _encode_target(y, arr.shape[0])
    d = arr.shape[1]
    scores = np.empty(d)
    empty_mass = np.empty(d)
    for start in range(0, d, chunk_size):
        block = arr[:, start:start + chunk_size]
        counts, _ = _class_counts(block, codes, classes.size, n_bins,
                                  strategy)
        sl = slice(start, start + block.shape[1])
        scores[sl], empty_mass[sl] = _score_counts(counts, eps, divergence)
    return _ranking_frame(scores, empty_mass, names)


def _ranking_frame(scores, empty_mass, names) -> pd.DataFrame:
    out = pd.DataFrame({"score": scores},
                       index=pd.Index(names, name="feature"))
    out["empty_bin_mass"] = empty_mass
    order = np.argsort(-scores, kind="stable")
    out = out.iloc[order]
    out.insert(1, "rank", np.arange(1, len(scores) + 1))
    return out


def noise_floor(y, n_bins: int = 10) -> float:
    """Expected score of a pure-noise feature: (B-1)(1/n0 + 1/n1), averaged
    over class pairs."""
    n_bins = _check_int(n_bins, "n_bins")
    codes, classes = _encode_target(y, len(y))
    sizes = np.bincount(codes, minlength=classes.size).astype(float)
    pairs = list(itertools.combinations(sizes, 2))
    return float(np.mean([(n_bins - 1) * (1.0 / a + 1.0 / b)
                          for a, b in pairs]))


def _bin_index(arr: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index of every cell, (n, d); -1 for non-finite values."""
    out = np.empty(arr.shape, dtype=np.intp)
    for j in range(arr.shape[1]):
        out[:, j] = np.searchsorted(edges[1:-1, j], arr[:, j], side="right")
    out[~np.isfinite(arr)] = -1
    return out


def _bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    m = p.size
    order = np.argsort(p, kind="stable")
    ranked = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def _permutation_null(bins, codes, n_classes, n_bins, n_permutations, rng,
                      eps, divergence):
    """Observed scores, empty-bin mass and (n_permutations, d) null scores.

    Edges do not depend on labels, so cells are binned once; each
    permutation is one bincount."""
    n, d = bins.shape
    stride = d * n_bins + 1
    base = np.where(bins >= 0, np.arange(d) * n_bins + bins, d * n_bins)
    base = base.ravel()

    def score(c):
        idx = base + np.repeat(c * stride, d)
        cnt = np.bincount(idx, minlength=n_classes * stride)
        cnt = cnt.reshape(n_classes, stride)[:, :-1]
        cnt = cnt.reshape(n_classes, d, n_bins).astype(np.float64)
        return _score_counts(cnt, eps, divergence)

    observed, empty_mass = score(codes)
    null = np.empty((n_permutations, d))
    for b in range(n_permutations):
        null[b] = score(rng.permutation(codes))[0]
    return observed, empty_mass, null


def permutation_test(X, y, n_bins: int = 10, *, n_permutations: int = 999,
                     alpha: float = 0.05, strategy: str = "quantile",
                     eps: float = DEFAULT_EPS,
                     divergence: str = "symmetric_kl",
                     seed=None) -> pd.DataFrame:
    """Permutation p-value per feature and a Benjamini-Hochberg cut at alpha.

    Returns the rank_features table plus null_mean, null_q95, p_value,
    q_value, selected."""
    n_bins = _check_args(n_bins, strategy, eps)
    n_permutations = _check_int(n_permutations, "n_permutations")
    _check_divergence(divergence)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    arr, names = _as_2d_float(X)
    codes, classes = _encode_target(y, arr.shape[0])
    bins = _bin_index(arr, bin_edges(arr, n_bins, strategy))
    rng = np.random.default_rng(seed)
    observed, empty_mass, null = _permutation_null(
        bins, codes, classes.size, n_bins, n_permutations, rng, eps,
        divergence)
    tol = 1e-10 * np.maximum(np.abs(observed), 1e-300)
    exceed = (null >= observed - tol).sum(axis=0)
    p = (1.0 + exceed) / (1.0 + n_permutations)

    out = _ranking_frame(observed, empty_mass, names)
    extra = pd.DataFrame({"null_mean": null.mean(0),
                          "null_q95": np.quantile(null, 0.95, axis=0),
                          "p_value": p, "q_value": _bh_qvalues(p)},
                         index=pd.Index(names, name="feature"))
    out = out.join(extra)
    out["selected"] = out["q_value"] <= alpha
    return out


PSI_RULE_OF_THUMB = (0.1, 0.25)


def drift_report(X_ref, X_new, n_bins: int = 10, *, eps: float = DEFAULT_EPS,
                 n_permutations: int = 999, alpha: float = 0.05,
                 seed=None) -> pd.DataFrame:
    """Per-feature drift between a reference and a new window.

    PSI (= symmetric KL on reference-decile bins), its noise level
    (B-1)(1/n_ref + 1/n_new),
    and a permutation test; drift is True when q <= alpha."""
    n_bins = _check_args(n_bins, "quantile", eps)
    ref, names = _as_2d_float(X_ref)
    new, names_new = _as_2d_float(X_new)
    if ref.shape[1] != new.shape[1] or not names.equals(names_new):
        raise ValueError("X_ref and X_new must have the same columns")
    edges = bin_edges(ref, n_bins, "quantile")

    def counts(arr):
        b = _bin_index(arr, edges)
        c = np.zeros((arr.shape[1], n_bins))
        for j in range(arr.shape[1]):
            ok = b[:, j] >= 0
            c[j] = np.bincount(b[ok, j], minlength=n_bins)
        return c

    psi = symmetric_kl(_smooth(counts(ref), eps), _smooth(counts(new), eps))
    n_ref = np.isfinite(ref).sum(0)
    n_new = np.isfinite(new).sum(0)
    with np.errstate(divide="ignore"):
        noise = (n_bins - 1) * (1.0 / n_ref + 1.0 / n_new)

    window = np.r_[np.zeros(len(ref), int), np.ones(len(new), int)]
    pooled = pd.DataFrame(np.vstack([ref, new]), columns=names)
    test = permutation_test(pooled, window, n_bins,
                            n_permutations=n_permutations, alpha=alpha,
                            eps=eps, seed=seed)
    lo, hi = PSI_RULE_OF_THUMB
    out = pd.DataFrame({
        "psi": psi,
        "rule_of_thumb": np.where(psi < lo, "stable",
                                  np.where(psi < hi, "minor", "major")),
        "noise_level": noise}, index=pd.Index(names, name="feature"))
    out = out.join(test[["p_value", "q_value"]])
    out["drift"] = out["q_value"] <= alpha
    return out.sort_values("psi", ascending=False, kind="stable")


def drop_redundant(X, ranking, k: int, max_abs_corr: float = 0.9) -> list:
    """Keep the first k features of a ranking with |Spearman rho| <=
    max_abs_corr to those kept."""
    k = _check_int(k, "k")
    if isinstance(ranking, pd.DataFrame):
        ranking = ranking["score"]
    corr = X[list(ranking.index)].rank().corr().abs().fillna(0.0)
    chosen: list = []
    for f in ranking.sort_values(ascending=False, kind="stable").index:
        if all(corr.loc[f, c] <= max_abs_corr for c in chosen):
            chosen.append(f)
            if len(chosen) == k:
                break
    return chosen
