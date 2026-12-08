"""Tests for kl_selector. Run with:  python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import entropy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kl_selector import (bin_edges, estimate_distributions, kl_divergence,  # noqa: E402
                         rank_features, symmetric_kl)


def reference_score(x, y, n_bins, strategy, eps):
    """Per-feature reference: numpy edges, searchsorted, bincount, scipy."""
    x = np.asarray(x, float)
    m = np.isfinite(x)
    if strategy == "quantile":
        e = np.quantile(x[m], np.linspace(0, 1, n_bins + 1))
    else:
        e = np.linspace(x[m].min(), x[m].max(), n_bins + 1)

    def pmf(v):
        c = np.bincount(np.searchsorted(
            e[1:-1], v, side="right"), minlength=n_bins).astype(float)
        c = c / c.sum() + eps
        return c / c.sum()

    p, q = pmf(x[m & (y == 0)]), pmf(x[m & (y == 1)])
    return entropy(p, q) + entropy(q, p)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n, d = 1500, 25
    y = (rng.random(n) < 0.35).astype(int)
    X = rng.normal(size=(n, d))
    X[:, :4] += 0.7 * y[:, None]
    X[:, 4] = rng.lognormal(0, 1.5, n) * (1 + y)
    X[:, 5] = 2.0                                   # constant
    X[::9, 6] = np.nan                              # missing values
    X[3, 7] = np.inf
    X[:, 8] = np.round(X[:, 8])                     # heavy ties
    X[:, 9] = np.where(rng.random(n) < 0.01, 1e9, X[:, 9])  # outliers
    return X, y


@pytest.mark.parametrize("strategy", ["quantile", "uniform"])
@pytest.mark.parametrize("n_bins", [1, 2, 5, 10, 33, 100])
def test_matches_scipy_reference(data, strategy, n_bins):
    X, y = data
    ours = rank_features(
        X,
        y,
        n_bins,
        strategy=strategy,
        eps=1e-8,
        chunk_size=7).score
    for j in range(X.shape[1]):
        assert ours[f"x{j}"] == pytest.approx(
            reference_score(X[:, j], y, n_bins, strategy, 1e-8), abs=1e-6)


def test_symmetric_kl_equals_two_directions():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(12), size=500)
    q = rng.dirichlet(np.ones(12), size=500)
    np.testing.assert_allclose(symmetric_kl(p, q), entropy(
        p, q, axis=1) + entropy(q, p, axis=1), atol=1e-12)
    np.testing.assert_allclose(
        kl_divergence(
            p, q), entropy(
            p, q, axis=1), atol=1e-12)
    np.testing.assert_allclose(symmetric_kl(p, q), symmetric_kl(q, p))


def test_kl_divergence_zero_conventions():
    assert kl_divergence([0.5, 0.5, 0.0], [0.25, 0.25, 0.5]
                         ) == pytest.approx(np.log(2))
    assert np.isinf(kl_divergence([0.5, 0.5], [1.0, 0.0]))


def test_symmetric_kl_rejects_unsmoothed():
    with pytest.raises(ValueError):
        symmetric_kl([0.5, 0.5], [1.0, 0.0])


def test_distributions_are_valid_and_positive(data):
    X, y = data
    for j in range(X.shape[1]):
        P, Q = estimate_distributions(X[:, j], y, 10)
        assert (P > 0).all() and (Q > 0).all()
        assert P.sum() == pytest.approx(1) and Q.sum() == pytest.approx(1)


def test_edges_are_shared_and_match_numpy(data):
    X, y = data
    x = X[:, 4]
    _, _, e = estimate_distributions(x, y, 10, return_edges=True)
    np.testing.assert_allclose(e, np.quantile(x, np.linspace(0, 1, 11)))
    np.testing.assert_allclose(
        bin_edges(X, 10)[:, 6], np.nanquantile(X[:, 6], np.linspace(0, 1, 11)))


def test_edge_cases_are_finite_and_constant_is_zero(data):
    X, y = data
    r = rank_features(X, y, 50)
    assert np.isfinite(r.score).all()
    assert r.loc["x5", "score"] == 0.0
    all_nan = rank_features(np.full((len(y), 1), np.nan), y, 10)
    assert all_nan.score.iloc[0] == 0.0


def test_label_swap_and_chunking_do_not_change_scores(data):
    X, y = data
    a = rank_features(X, y, 10).score
    b = rank_features(X, 1 - y, 10).score.reindex(a.index)
    c = rank_features(X, y, 10, chunk_size=3).score.reindex(a.index)
    np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(a, c, atol=0)


def test_quantile_score_invariant_to_monotone_transform(data):
    X, y = data
    x = X[:, 4]                                       # positive, skewed
    s1 = symmetric_kl(*estimate_distributions(x, y, 10))
    s2 = symmetric_kl(*estimate_distributions(np.log(x), y, 10))
    assert s1 == pytest.approx(s2, abs=1e-12)


def test_ranking_finds_signal(data):
    X, y = data
    top = set(rank_features(X, y, 10).index[:5])
    assert top == {"x0", "x1", "x2", "x3", "x4"}


def test_dataframe_names_and_label_types():
    X = pd.DataFrame({"a": [1.0, 2, 3, 4, 5, 6], "b": [6.0, 5, 4, 3, 2, 1]})
    y = pd.Series(["no", "no", "no", "yes", "yes", "yes"])
    r = rank_features(X, y, 3)
    assert list(r.columns) == ["score", "rank"] and set(r.index) == {"a", "b"}


@pytest.mark.parametrize("bad_y", [np.zeros(6), np.array([0, 1, 2, 0, 1, 2]),
                                   np.array([0, 1, np.nan, 0, 1, 0])])
def test_invalid_targets_raise(bad_y):
    with pytest.raises(ValueError):
        rank_features(np.arange(12.0).reshape(6, 2), bad_y)


@pytest.mark.parametrize("kwargs",
                         [{"n_bins": 0},
                          {"strategy": "kmeans"},
                             {"eps": 0}])
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        rank_features(
            np.arange(12.0).reshape(
                6, 2), [
                0, 1, 0, 1, 0, 1], **kwargs)


@pytest.mark.parametrize("n_bins", [5, 10, 37])
def test_uniform_edges_match_linspace_on_real_data(n_bins):
    """Regression: real data has values exactly on np.linspace edges; a 1-ulp
    difference in edge arithmetic moved them to the neighbouring bin."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from datasets import load_cancer_noisy
    X, y, _ = load_cancer_noisy()
    y = y.to_numpy()
    ours = rank_features(X, y, n_bins, strategy="uniform", eps=1e-8).score
    for c in X:
        assert ours[c] == pytest.approx(
            reference_score(
                X[c].to_numpy(),
                y,
                n_bins,
                "uniform",
                1e-8),
            abs=1e-6)
