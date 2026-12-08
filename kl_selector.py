"""
Symmetric KL-divergence feature selector, written with numpy and pandas only.

The three functions required by the assignment (Part 2) are

    estimate_distributions(feature, target, n_bins)  -> (P, Q)
    symmetric_kl(p, q)                               -> D_KL(P||Q) + D_KL(Q||P)
    rank_features(X, y, n_bins)                      -> DataFrame ranking

plus ``kl_divergence`` (one direction), ``bin_edges`` (the shared edges),
``noise_floor`` (the expected score of a pure-noise feature),
``jensen_shannon`` (a bounded alternative that needs no smoothing) and
``drop_redundant`` (skip near-duplicates when taking the top k).

Design decisions (justified in the notebook, Part 1):

* Bin edges come from the POOLED values of both classes, so bin ``i`` covers
  exactly the same value range for P and for Q.
* Binning matches ``np.searchsorted(edges[1:-1], x, side="right")``: bin ``i``
  is ``[edge_i, edge_{i+1})`` and the last bin also holds the maximum.
* Default binning is equal-frequency (quantile). Equal-width is available with
  ``strategy="uniform"``.
* Smoothing follows the handout: ``P'(i) = (P(i) + eps) / sum(P + eps)``.
  The default eps is 1e-3 (see the notebook, Part 1 Q2).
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

Requires Python >= 3.9, numpy >= 1.24, pandas >= 2.0.
"""

from __future__ import annotations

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
]

DEFAULT_EPS = 1e-3
_STRATEGIES = ("quantile", "uniform")


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------
def _as_2d_float(X) -> tuple[np.ndarray, pd.Index]:
    """Return X as float64 (n_samples, n_features) plus its column labels.

    DataFrame column labels are kept as they are (not converted to str), so
    ``X[rank_features(X, y).index[:k]]`` always works.
    """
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


def _binary_target(y, n_samples: int) -> np.ndarray:
    """Encode a two-class target as a boolean mask (True = higher label)."""
    if isinstance(y, (pd.Series, pd.DataFrame)):
        y = y.to_numpy()
    y = np.asarray(y).ravel()
    if y.shape[0] != n_samples:
        raise ValueError(
            f"target has {y.shape[0]} rows, features have {n_samples}")
    classes = pd.unique(y)
    if pd.isna(classes).any():
        raise ValueError("target contains missing values")
    if classes.size != 2:
        raise ValueError(
            f"target must have exactly 2 classes, found {classes.size}")
    try:
        higher = np.sort(classes)[1]
    except TypeError as err:
        raise ValueError(
            f"the class labels cannot be ordered: {list(classes)}") from err
    is_q = y == higher
    smallest = int(min(is_q.sum(), (~is_q).sum()))
    if smallest < 2:
        warnings.warn(f"the smaller class has only {smallest} sample(s); "
                      "its histogram, and every score, is meaningless",
                      stacklevel=3)
    return is_q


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
    """Sort a (d, m) block row-wise IN PLACE, non-finite values moved to the
    end (as NaN). Returns the block and the number of finite values per
    row."""
    finite = np.isfinite(rows)
    n_finite = finite.sum(axis=1)
    if not finite.all():
        rows[~finite] = np.nan           # NaN sorts after every number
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
        # numpy's default "linear" quantile, on the sorted finite values
        # h has shape (n_bins + 1, d)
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
    n_bins = _check_args(n_bins, strategy, 1.0)
    arr, _ = _as_2d_float(X)
    srt, n_finite = _sort_rows(np.array(arr.T, dtype=np.float64, order="C"))
    return _edges_from_sorted(srt, n_finite, n_bins, strategy)


def _count_below(srt: np.ndarray, n_finite: np.ndarray,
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
                  strategy: str):
    """Raw class histograms on shared edges: (P_counts, Q_counts, edges).

    block is (n_samples, d). P_counts and Q_counts have shape (d, n_bins);
    edges (n_bins + 1, d).
    """
    # One gather: feature-major (d, n) with all class-P samples first, then Q.
    n_p = int((~is_q).sum())
    order = np.concatenate([np.flatnonzero(~is_q), np.flatnonzero(is_q)])
    rows = np.take(block.T, order, axis=1)          # new C-contiguous array
    # views into rows, each sorted in place
    halves = [_sort_rows(rows[:, :n_p]), _sort_rows(rows[:, n_p:])]
    n_fin = halves[0][1] + halves[1][1]

    if strategy == "quantile":
        # Each row is now two sorted runs; the pooled sort gives the quantiles.
        pooled = np.sort(rows, axis=1, kind="stable")
        edges = _edges_from_sorted(pooled, n_fin, n_bins, strategy)
        del pooled
    else:                               # min / max of the pooled values
        lo = np.fmin(halves[0][0][:, 0], halves[1][0][:, 0])
        hi = np.fmax(*(h[np.arange(len(h)), np.maximum(c - 1, 0)]
                       for h, c in halves))
        ok = n_fin > 0
        lo, hi = np.where(ok, lo, 0.0), np.where(ok, hi, 0.0)
        # same as np.linspace per column
        edges = np.linspace(lo, hi, n_bins + 1, axis=0)
        edges = np.maximum.accumulate(edges, axis=0)

    inner = np.ascontiguousarray(edges[1:-1].T)    # (d, n_bins - 1)
    counts = []
    for srt, n_c in halves:
        below = _count_below(srt, n_c, inner)   # values before edge i
        zero = np.zeros((srt.shape[0], 1), np.intp)
        cum = np.concatenate([zero, below, n_c[:, None]], axis=1)
        counts.append(np.diff(cum, axis=1).astype(np.float64))
    return counts[0], counts[1], edges


def _smooth(counts: np.ndarray, eps: float) -> np.ndarray:
    """Counts -> PMF -> smoothed PMF, row-wise: (P + eps) / sum(P + eps)."""
    totals = counts.sum(axis=-1, keepdims=True)
    pmf = np.divide(counts, totals, out=np.zeros_like(counts),
                    where=totals > 0)
    # A class with no finite value has an all-zero PMF; it becomes uniform.
    pmf = pmf + eps
    return pmf / pmf.sum(axis=-1, keepdims=True)


def _pmf(counts: np.ndarray) -> np.ndarray:
    """Counts -> unsmoothed PMF (an all-zero row stays all zero)."""
    totals = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts),
                     where=totals > 0)


# ---------------------------------------------------------------------------
# Divergences
# ---------------------------------------------------------------------------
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

    which needs one log per distribution and makes every term >= 0.

    A bin that is zero in BOTH distributions contributes 0. A bin that is zero
    in only one of them makes the divergence infinite; that is refused with a
    ValueError, because it means the PMFs were not smoothed.
    """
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
    """Jensen-Shannon divergence, in nats, on the last axis.

    JS(P, Q) = 0.5 D(P||M) + 0.5 D(Q||M) with M = (P + Q) / 2. M is positive
    wherever P or Q is, so JS is finite WITHOUT smoothing, is bounded by ln 2,
    and its square root is a metric. Used in the notebook as an epsilon-free
    cross-check on symmetric KL.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def estimate_distributions(feature, target, n_bins: int = 10, *,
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
        renormalizing. Must be finite and > 0.
    return_edges : bool, also return the shared bin edges.

    Returns
    -------
    P, Q : ndarray, shape (n_bins,), each strictly positive and summing to 1.
    edges : ndarray, shape (n_bins + 1,), only if ``return_edges``.
    """
    n_bins = _check_args(n_bins, strategy, eps)
    if isinstance(feature, pd.Series):
        feature = feature.to_numpy(dtype=np.float64, na_value=np.nan)
    arr = np.asarray(feature, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("feature must be 1-D; use rank_features for a matrix")
    arr = arr[:, None]
    is_q = _binary_target(target, arr.shape[0])
    p_counts, q_counts, edges = _class_counts(arr, is_q, n_bins, strategy)
    P, Q = _smooth(p_counts, eps)[0], _smooth(q_counts, eps)[0]
    return (P, Q, edges[:, 0]) if return_edges else (P, Q)


def rank_features(X, y, n_bins: int = 10, *, strategy: str = "quantile",
                  eps: float = DEFAULT_EPS, chunk_size: int = 256,
                  divergence: str = "symmetric_kl") -> pd.DataFrame:
    """Score every feature by the divergence between the classes; rank them.

    Parameters
    ----------
    X : DataFrame or array, shape (n_samples, n_features)
    y : array-like, shape (n_samples,), exactly two classes.
    n_bins, strategy, eps : see ``estimate_distributions``.
    chunk_size : features processed per vectorized block. It only bounds
        memory; the result does not depend on it.
    divergence : "symmetric_kl" (default, smoothed with eps) or
        "jensen_shannon" (computed on the unsmoothed PMFs; eps is ignored).

    Returns
    -------
    DataFrame indexed by feature (DataFrame column labels are kept as they
    are; arrays get "x0", "x1", ...) with columns ``score`` (nats), ``rank``
    (1 = most informative) and ``empty_bin_mass``: the probability mass of
    each class that sits in bins the other class leaves empty. With symmetric
    KL that mass is charged about ln(1/eps) nats, so a large value means the
    score is driven by eps rather than measured. Sorted by rank; ties keep the
    original column order.
    """
    n_bins = _check_args(n_bins, strategy, eps)
    chunk_size = _check_int(chunk_size, "chunk_size")
    if divergence not in ("symmetric_kl", "jensen_shannon"):
        raise ValueError(
            "divergence must be 'symmetric_kl' or 'jensen_shannon'")
    arr, names = _as_2d_float(X)
    is_q = _binary_target(y, arr.shape[0])
    d = arr.shape[1]
    scores = np.empty(d)
    empty_mass = np.empty(d)
    for start in range(0, d, chunk_size):
        block = arr[:, start:start + chunk_size]
        p_counts, q_counts, _ = _class_counts(block, is_q, n_bins, strategy)
        sl = slice(start, start + block.shape[1])
        p_raw, q_raw = _pmf(p_counts), _pmf(q_counts)
        empty_mass[sl] = ((p_raw * (q_counts == 0)).sum(1)
                          + (q_raw * (p_counts == 0)).sum(1))
        if divergence == "symmetric_kl":
            scores[sl] = symmetric_kl(_smooth(p_counts, eps),
                                      _smooth(q_counts, eps))
        else:
            scores[sl] = jensen_shannon(p_raw, q_raw)

    out = pd.DataFrame({"score": scores},
                       index=pd.Index(names, name="feature"))
    out["empty_bin_mass"] = empty_mass
    order = np.argsort(-scores, kind="stable")
    out = out.iloc[order]
    out.insert(1, "rank", np.arange(1, d + 1))
    return out


def noise_floor(y, n_bins: int = 10) -> float:
    """Expected symmetric-KL score of a pure-noise feature: (B-1)(1/n0 + 1/n1).

    Second-order (chi-square) approximation for two classes drawn from the same
    continuous distribution with B occupied bins. Tied or discrete features use
    fewer bins and sit lower. A feature should score clearly above this.
    """
    n_bins = _check_int(n_bins, "n_bins")
    is_q = _binary_target(y, len(y))
    n1 = int(is_q.sum())
    n0 = int(is_q.size - n1)
    return (n_bins - 1) * (1.0 / n0 + 1.0 / n1)


def drop_redundant(X, ranking, k: int, max_abs_corr: float = 0.9) -> list:
    """Walk down a ranking and keep the first k features that are not
    near-duplicates of one already kept (|Spearman rho| > max_abs_corr).

    Works with any selector's ranking: ``ranking`` is a Series of scores
    (higher = better) or a DataFrame with a ``score`` column, indexed by the
    columns of the DataFrame X. Use training data only.
    """
    k = _check_int(k, "k")
    if isinstance(ranking, pd.DataFrame):
        ranking = ranking["score"]
    corr = X[list(ranking.index)].rank().corr().abs().fillna(0.0)   # Spearman
    chosen: list = []
    for f in ranking.sort_values(ascending=False, kind="stable").index:
        if all(corr.loc[f, c] <= max_abs_corr for c in chosen):
            chosen.append(f)
            if len(chosen) == k:
                break
    return chosen
