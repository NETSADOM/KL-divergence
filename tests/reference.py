"""Per-feature scipy reference shared by the tests and the notebook."""
import numpy as np
from scipy.stats import entropy


def reference_score(x, y, n_bins, strategy, eps):
    """numpy edges + searchsorted + bincount, scipy for the divergence."""
    x = np.asarray(x, float)
    y = np.asarray(y)
    m = np.isfinite(x)
    if strategy == "quantile":
        e = np.quantile(x[m], np.linspace(0, 1, n_bins + 1))
    else:
        e = np.linspace(x[m].min(), x[m].max(), n_bins + 1)

    def pmf(v):
        b = np.searchsorted(e[1:-1], v, side="right")
        c = np.bincount(b, minlength=n_bins).astype(float)
        c = c / c.sum() + eps
        return c / c.sum()

    p, q = pmf(x[m & (y == 0)]), pmf(x[m & (y == 1)])
    return entropy(p, q) + entropy(q, p)


def reference_multiclass_score(x, y, n_bins, strategy, eps):
    """Mean pairwise symmetric KL, every class on the edges of ALL the data."""
    from itertools import combinations
    x = np.asarray(x, float)
    y = np.asarray(y)
    m = np.isfinite(x)
    if strategy == "quantile":
        e = np.quantile(x[m], np.linspace(0, 1, n_bins + 1))
    else:
        e = np.linspace(x[m].min(), x[m].max(), n_bins + 1)

    def pmf(v):
        b = np.searchsorted(e[1:-1], v, side="right")
        c = np.bincount(b, minlength=n_bins).astype(float)
        c = c / c.sum() + eps
        return c / c.sum()

    pmfs = [pmf(x[m & (y == c)]) for c in np.unique(y)]
    return np.mean([entropy(p, q) + entropy(q, p)
                    for p, q in combinations(pmfs, 2)])
