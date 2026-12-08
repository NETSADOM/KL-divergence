"""
Symmetric KL-divergence feature selector, written with numpy and pandas only.

The three functions required by the assignment (Part 2) are

    estimate_distributions(feature, target, n_bins)  -> (P, Q)
    symmetric_kl(p, q)                               -> D_KL(P||Q) + D_KL(Q||P)
    rank_features(X, y, n_bins)                      -> DataFrame ranking

plus ``kl_divergence`` (one direction) and ``bin_edges`` (the shared edges).

Design decisions (justified in the notebook, Part 1):

* Bin edges come from the POOLED values of both classes, so bin ``i`` covers
  exactly the same value range for P and for Q.
* Binning matches ``np.searchsorted(edges[1:-1], x, side="right")``: bin ``i``
  is ``[edge_i, edge_{i+1})`` and the last bin also holds the maximum.
* Default binning is equal-frequency (quantile). Equal-width is available with
  ``strategy="uniform"``.
* Smoothing follows the handout: ``P'(i) = (P(i) + eps) / sum(P + eps)``.
* Non-finite values (NaN, +/-inf) are treated as missing and ignored for that
  feature. A constant feature puts both classes in one bin, so its score is 0.

How the counting is vectorized
------------------------------
Assigning a bin to each of the n x d cells and then histogramming is the
obvious route, but it costs a search per cell. Here every feature's values are
sorted once per class (one ``np.sort`` call on a (d, n) block). For sorted
data, "how many values of class c fall below edge e" is a single position in
the sorted row, so the whole histogram needs only d x (n_bins - 1) lookups.
Those are found with a vectorized binary search (``_count_below``): log2(n)
rounds of exact comparisons, run on all features and edges at once. Features
are processed in chunks to keep peak memory bounded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "DEFAULT_EPS",
    "bin_edges",
    "estimate_distributions",
    "kl_divergence",
    "symmetric_kl",
    "rank_features",
]

DEFAULT_EPS = 1e-8
_STRATEGIES = ("quantile", "uniform")


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------
def _as_2d_float(X) -> tuple[np.ndarray, list]:
    """Return X as float64 (n_samples, n_features) plus its column names."""
    if isinstance(X, pd.DataFrame):
        names = [str(c) for c in X.columns]
        arr = X.to_numpy(dtype=np.float64, copy=False)
    else:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        names = [f"x{j}" for j in range(arr.shape[1])]
    if arr.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {arr.shape}")
    return arr, names


def _binary_target(y, n_samples: int) -> np.ndarray:
    """Encode a two-class target as a boolean mask (True = higher label)."""
    if isinstance(y, (pd.Series, pd.DataFrame)):
        y = y.to_numpy()
    y = np.asarray(y).ravel()
    if y.shape[0] != n_samples:
        raise ValueError(
            f"target has {
                y.shape[0]} rows, features have {n_samples}")
    classes = pd.unique(y)
    if pd.isna(classes).any():
        raise ValueError("target contains missing values")
    if classes.size != 2:
        raise ValueError(
            f"target must have exactly 2 classes, found {
                classes.size}")
    return y == np.sort(classes)[1]


def _check_args(n_bins: int, strategy: str, eps: float) -> None:
    if int(n_bins) != n_bins or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    if strategy not in _STRATEGIES:
        raise ValueError(f"strategy must be one of {_STRATEGIES}")
    if not eps > 0:
        raise ValueError("eps must be > 0 (it is what keeps the log finite)")


def _sorted_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(d, n) feature-major array -> sorted copy, non-finite moved to the end.

    Also returns the number of finite values per row (feature).
    """
    rows = np.array(rows, dtype=np.float64, order="C")              # own copy
    finite = np.isfinite(rows)
    n_finite = finite.sum(axis=1)
    if not finite.all():
        # NaN sorts after every number
        rows[~finite] = np.nan
    rows.sort(axis=1)
    return rows, n_finite


# ---------------------------------------------------------------------------
# Binning
# ---------------------------------------------------------------------------
def _edges_from_sorted(srt, n_finite, n_bins, strategy) -> np.ndarray:
    """Shared edges, shape (n_bins + 1, d), from pooled sorted rows (d, n)."""
    d = srt.shape[0]
    rows = np.arange(d)
    last = np.maximum(n_finite - 1, 0)
    if strategy == "quantile":
        # numpy's default "linear" quantile, computed on the sorted finite
        # values
        # (n_bins+1, d)
        h = np.linspace(0.0, 1.0, n_bins + 1)[:, None] * last
        below = np.floor(h).astype(np.intp)
        above = np.minimum(below + 1, last)
        lo_v, hi_v = srt[rows, below], srt[rows, above]
        edges = lo_v + (h - below) * (hi_v - lo_v)
    else:
        lo, hi = srt[:, 0], srt[rows, last]
        # same as np.linspace per column
        edges = np.linspace(lo, hi, n_bins + 1, axis=0)
    edges = np.where(n_finite > 0, edges, 0.0)     # all-missing column
    return np.maximum.accumulate(edges, axis=0)    # guard against float jitter


def bin_edges(X, n_bins: int = 10, strategy: str = "quantile") -> np.ndarray:
    """Shared bin edges for every column of X, from the pooled data.

    Returns an array of shape (n_bins + 1, n_features); column j holds the
    edges of feature j. Non-finite values are ignored; a column with no
    finite value gets edges at 0. Quantile edges equal ``np.nanquantile``.
    """
    _check_args(n_bins, strategy, 1.0)
    arr, _ = _as_2d_float(X)
    srt, n_finite = _sorted_rows(arr.T)
    return _edges_from_sorted(srt, n_finite, n_bins, strategy)


def _count_below(
        srt: np.ndarray,
        n_finite: np.ndarray,
        targets: np.ndarray) -> np.ndarray:
    """Vectorized ``searchsorted(row_j, t, side="left")`` over many rows.

    srt      : (d, m) rows sorted ascending, finite values first.
    n_finite : (d,)   number of finite values in each row.
    targets  : (d, k) values to look up in the matching row.
    Returns (d, k) counts of finite values strictly below each target.

    A plain binary search, run on all d x k queries together: about log2(m)
    rounds of exact comparisons, independent of how many cells there are.
    """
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


def _class_counts(block: np.ndarray, is_q: np.ndarray, n_bins: int,
                  strategy: str, edges: np.ndarray | None = None):
    """Raw class histograms on shared edges: (P_counts, Q_counts, edges).

    block is (n_samples, d). P_counts and Q_counts have shape (d, n_bins);
    edges (n_bins + 1, d).
    """
    # One gather: feature-major (d, n) with all class-P samples first, then
    # class Q.
    n_p = int((~is_q).sum())
    order = np.concatenate([np.flatnonzero(~is_q), np.flatnonzero(is_q)])
    rows = np.take(block.T, order, axis=1)          # new C-contiguous array
    finite = np.isfinite(rows)
    if not finite.all():
        # NaN sorts after every number
        rows[~finite] = np.nan
    halves = [(rows[:, :n_p], finite[:, :n_p].sum(axis=1)),
              (rows[:, n_p:], finite[:, n_p:].sum(axis=1))]
    for half, _ in halves:
        # in place, each class separately
        half.sort(axis=1)

    if edges is None:
        n_fin = halves[0][1] + halves[1][1]
        if strategy == "quantile":
            # Each row is now two sorted runs; a stable sort (timsort)
            # merges them
            # in linear time, giving the pooled sorted values for the
            # quantiles.
            pooled = np.sort(rows, axis=1, kind="stable")
            edges = _edges_from_sorted(pooled, n_fin, n_bins, strategy)
            del pooled
        else:                          # min / max of the pooled values
            lo = np.fmin(halves[0][0][:, 0], halves[1][0][:, 0])
            hi = np.fmax(*(h[np.arange(len(h)), np.maximum(c - 1, 0)]
                         for h, c in halves))
            ok = n_fin > 0
            lo, hi = np.where(ok, lo, 0.0), np.where(ok, hi, 0.0)
            # == np.linspace per column
            edges = np.linspace(lo, hi, n_bins + 1, axis=0)
            edges = np.maximum.accumulate(edges, axis=0)

    inner = np.ascontiguousarray(edges[1:-1].T)    # (d, n_bins - 1)
    counts = []
    for srt, n_c in halves:
        if srt.shape[1] == 0:          # cannot happen for a 2-class y
            counts.append(np.zeros((srt.shape[0], n_bins)))
            continue
        # values in bins before edge i
        below = _count_below(srt, n_c, inner)
        cum = np.concatenate(
            [np.zeros((srt.shape[0], 1), np.intp), below, n_c[:, None]],
            axis=1)
        counts.append(np.diff(cum, axis=1).astype(np.float64))
    return counts[0], counts[1], edges


def _smooth(counts: np.ndarray, eps: float) -> np.ndarray:
    """Counts -> PMF -> smoothed PMF, row-wise: (P + eps) / sum(P + eps)."""
    totals = counts.sum(axis=-1, keepdims=True)
    pmf = np.divide(
        counts,
        totals,
        out=np.zeros_like(counts),
        where=totals > 0)
    # A class with no finite value has an all-zero PMF; it becomes uniform
    # here.
    pmf = pmf + eps
    return pmf / pmf.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def estimate_distributions(
        feature,
        target,
        n_bins: int = 10,
        *,
        strategy: str = "quantile",
        eps: float = DEFAULT_EPS,
        return_edges: bool = False):
    """Class-conditional PMFs of one continuous feature on shared bins.

    Parameters
    ----------
    feature : array-like, shape (n_samples,)
    target : array-like, shape (n_samples,), exactly two classes.
        P is the distribution of the lower class label, Q of the higher one.
    n_bins : int
    strategy : "quantile" (equal-frequency, default) or "uniform" (equal-width)
    eps : float, Laplace smoothing constant added to every bin before
        renormalizing.
    return_edges : bool, also return the shared bin edges.

    Returns
    -------
    P, Q : ndarray, shape (n_bins,), each strictly positive and summing to 1.
    edges : ndarray, shape (n_bins + 1,), only if ``return_edges``.
    """
    _check_args(n_bins, strategy, eps)
    if isinstance(feature, pd.Series):
        feature = feature.to_numpy()
    arr = np.asarray(feature, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("feature must be 1-D; use rank_features for a matrix")
    arr = arr[:, None]
    is_q = _binary_target(target, arr.shape[0])
    p_counts, q_counts, edges = _class_counts(arr, is_q, n_bins, strategy)
    P, Q = _smooth(p_counts, eps)[0], _smooth(q_counts, eps)[0]
    return (P, Q, edges[:, 0]) if return_edges else (P, Q)


def kl_divergence(p, q) -> np.ndarray:
    """D_KL(P || Q) = sum_i P(i) log(P(i) / Q(i)), in nats, on the last axis.

    Uses the convention 0 * log(0 / q) = 0. Returns +inf when some P(i) > 0 has
    Q(i) = 0, which is the case Laplace smoothing exists to prevent.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(p / q), 0.0)
    return terms.sum(axis=-1)


def symmetric_kl(p, q) -> np.ndarray:
    """Symmetric KL (Jeffreys divergence): D_KL(P||Q) + D_KL(Q||P), in nats.

    Vectorized over leading axes: ``p`` and ``q`` may be (n_bins,) or
    (n_features, n_bins); the sum runs over the last axis. Uses the identity

        D(P||Q) + D(Q||P) = sum_i (P(i) - Q(i)) * (log P(i) - log Q(i)),

    which needs one log per distribution and makes every term >= 0. Inputs must
    be strictly positive (smoothed) PMFs.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(
            f"p and q must have the same shape, got {
                p.shape} vs {
                q.shape}")
    if (p <= 0).any() or (q <= 0).any():
        raise ValueError(
            "p and q must be strictly positive; smooth them first")
    return ((p - q) * (np.log(p) - np.log(q))).sum(axis=-1)


def rank_features(
        X,
        y,
        n_bins: int = 10,
        *,
        strategy: str = "quantile",
        eps: float = DEFAULT_EPS,
        chunk_size: int = 256) -> pd.DataFrame:
    """Score every feature by symmetric KL between the classes; rank them.

    Parameters
    ----------
    X : DataFrame or array, shape (n_samples, n_features)
    y : array-like, shape (n_samples,), exactly two classes.
    n_bins, strategy, eps : see ``estimate_distributions``.
    chunk_size : features processed per vectorized block. It only bounds
        memory; the result does not depend on it.

    Returns
    -------
    DataFrame indexed by feature name with columns ``score`` (symmetric KL,
    nats) and ``rank`` (1 = most informative), sorted by rank. Ties keep the
    original column order.
    """
    _check_args(n_bins, strategy, eps)
    arr, names = _as_2d_float(X)
    is_q = _binary_target(y, arr.shape[0])
    d = arr.shape[1]
    scores = np.empty(d)
    for start in range(0, d, chunk_size):
        block = arr[:, start:start + chunk_size]
        p_counts, q_counts, _ = _class_counts(block, is_q, n_bins, strategy)
        scores[start:start + block.shape[1]] = symmetric_kl(
            _smooth(p_counts, eps), _smooth(q_counts, eps))

    out = pd.DataFrame({"score": scores},
                       index=pd.Index(names, name="feature"))
    out = out.iloc[np.argsort(-scores, kind="stable")]
    out["rank"] = np.arange(1, d + 1)
    return out
