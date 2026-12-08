"""Tests for kl_selector. Run with:  python -m pytest -q"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy

from datasets import load_cancer_noisy
from kl_selector import (DEFAULT_EPS, bin_edges, drop_redundant,
                         estimate_distributions, jensen_shannon,
                         kl_divergence, noise_floor, rank_features,
                         symmetric_kl)
from tests.reference import reference_score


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


# --- correctness against an independent reference -------------------------
@pytest.mark.parametrize("strategy", ["quantile", "uniform"])
@pytest.mark.parametrize("n_bins", [1, 2, 5, 10, 33, 100])
@pytest.mark.parametrize("eps", [1e-8, 1e-3])
def test_matches_scipy_reference(data, strategy, n_bins, eps):
    X, y = data
    ours = rank_features(X, y, n_bins, strategy=strategy, eps=eps,
                         chunk_size=7).score
    for j in range(X.shape[1]):
        assert ours[f"x{j}"] == pytest.approx(
            reference_score(X[:, j], y, n_bins, strategy, eps), abs=1e-6)


@pytest.mark.parametrize("n_bins", [5, 10, 37])
def test_uniform_edges_match_linspace_on_real_data(n_bins):
    """Regression: real data has values exactly on np.linspace edges; a 1-ulp
    difference in edge arithmetic moved them to the neighbouring bin."""
    X, y, _ = load_cancer_noisy()
    y = y.to_numpy()
    ours = rank_features(X, y, n_bins, strategy="uniform", eps=1e-8).score
    for c in X:
        assert ours[c] == pytest.approx(
            reference_score(X[c].to_numpy(), y, n_bins, "uniform", 1e-8),
            abs=1e-6)


def test_symmetric_kl_equals_two_directions():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(12), size=500)
    q = rng.dirichlet(np.ones(12), size=500)
    np.testing.assert_allclose(symmetric_kl(p, q),
                               entropy(p, q, axis=1) + entropy(q, p, axis=1),
                               atol=1e-12)
    np.testing.assert_allclose(kl_divergence(p, q), entropy(p, q, axis=1),
                               atol=1e-12)
    np.testing.assert_allclose(symmetric_kl(p, q), symmetric_kl(q, p))


def test_jensen_shannon_matches_scipy_and_needs_no_smoothing():
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.full(8, 0.3), size=200)
    q = rng.dirichlet(np.full(8, 0.3), size=200)
    p[:, 0] = 0
    p /= p.sum(1, keepdims=True)                    # exact zeros on purpose
    np.testing.assert_allclose(jensen_shannon(p, q),
                               jensenshannon(p, q, axis=1) ** 2, atol=1e-12)
    assert (jensen_shannon(p, q) <= np.log(2) + 1e-12).all()


def test_kl_divergence_zero_conventions():
    assert kl_divergence([0.5, 0.5, 0.0], [0.25, 0.25, 0.5]) \
        == pytest.approx(np.log(2))
    assert np.isinf(kl_divergence([0.5, 0.5], [1.0, 0.0]))


def test_symmetric_kl_zero_handling():
    with pytest.raises(ValueError):
        symmetric_kl([0.5, 0.5], [1.0, 0.0])      # zero on one side: infinite
    # zero on both sides: fine
    assert symmetric_kl([0.5, 0.5, 0.0], [0.5, 0.5, 0.0]) == 0.0
    with pytest.raises(ValueError):
        symmetric_kl([1.5, -0.5], [0.5, 0.5])


# --- distributions, edges, invariances -------------------------------------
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
        bin_edges(X, 10)[:, 6],
        np.nanquantile(X[:, 6], np.linspace(0, 1, 11)))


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


def test_empty_bin_mass():
    y = np.arange(100) % 2           # balanced: the median splits the classes
    sep = np.where(y == 1, 100.0, 0.0) + np.arange(100)
    r = rank_features(np.c_[sep, np.full(100, 2.0)], y, 2)
    # both bins one-sided; the constant feature has one shared bin
    assert r.loc["x0", "empty_bin_mass"] == pytest.approx(2.0)
    assert r.loc["x1", "empty_bin_mass"] == 0.0


def test_default_eps_is_the_documented_choice():
    assert DEFAULT_EPS == 1e-3


# --- noise floor and redundancy filter -------------------------------------
def test_noise_floor_matches_simulation():
    rng = np.random.default_rng(3)
    y = (rng.random(3000) < 0.3).astype(int)
    X = rng.normal(size=(3000, 400))
    observed = rank_features(X, y, 20, eps=1e-8).score.mean()
    assert observed == pytest.approx(noise_floor(y, 20), rel=0.1)


def test_drop_redundant_skips_near_copies():
    rng = np.random.default_rng(4)
    a = rng.normal(size=500)
    X = pd.DataFrame({"a": a, "a_copy": a + rng.normal(0, 0.05, 500),
                      "b": rng.normal(size=500), "const": 1.0})
    scores = pd.Series({"a": 3.0, "a_copy": 2.9, "b": 1.0, "const": 0.5})
    assert drop_redundant(X, scores, 2) == ["a", "b"]
    assert drop_redundant(X, scores, 3) == ["a", "b", "const"]
    assert drop_redundant(X, scores, 2, max_abs_corr=1.0) == ["a", "a_copy"]


# --- input handling --------------------------------------------------------
def test_dataframe_names_and_label_types():
    X = pd.DataFrame({"a": [1.0, 2, 3, 4, 5, 6], "b": [6.0, 5, 4, 3, 2, 1]})
    y = pd.Series(["no", "no", "no", "yes", "yes", "yes"])
    r = rank_features(X, y, 3)
    assert list(r.columns) == ["score", "rank", "empty_bin_mass"]
    assert set(r.index) == {"a", "b"}


def test_integer_column_labels_round_trip():
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(size=(100, 4)))
    y = rng.integers(0, 2, 100)
    top = rank_features(X, y).index[:2]
    assert X[top].shape == (100, 2)      # used to raise KeyError ('0' vs 0)


def test_nullable_dtype_with_missing_values():
    col = pd.array([1.0, None, 3.0, 4.0, 5.0, 6.0], dtype="Float64")
    X = pd.DataFrame({"a": col})
    r = rank_features(X, [0, 0, 0, 1, 1, 1], 2)
    assert np.isfinite(r.score).all()


@pytest.mark.parametrize("bad_y", [
    np.zeros(6), np.array([0, 1, 2, 0, 1, 2]),
    np.array([0, 1, np.nan, 0, 1, 0]),
    np.array(["a", 1, "a", 1, "a", 1], dtype=object)])
def test_invalid_targets_raise(bad_y):
    with pytest.raises(ValueError):
        rank_features(np.arange(12.0).reshape(6, 2), bad_y)


@pytest.mark.parametrize("kwargs", [
    {"n_bins": 0}, {"n_bins": True}, {"n_bins": 2.5}, {"strategy": "kmeans"},
    {"eps": 0}, {"eps": np.inf}, {"eps": np.nan}, {"chunk_size": 0},
    {"chunk_size": -1}, {"divergence": "hellinger"}])
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        rank_features(np.arange(12.0).reshape(6, 2), [0, 1, 0, 1, 0, 1],
                      **kwargs)


def test_integral_float_n_bins_is_accepted():
    X, y = np.arange(12.0).reshape(6, 2), [0, 1, 0, 1, 0, 1]
    pd.testing.assert_frame_equal(rank_features(X, y, 2.0),
                                  rank_features(X, y, 2))


def test_duplicate_columns_raise():
    X = pd.DataFrame(np.ones((4, 2)), columns=["a", "a"])
    with pytest.raises(ValueError):
        rank_features(X, [0, 1, 0, 1])


def test_tiny_class_warns():
    y = np.zeros(50, int)
    y[0] = 1
    with pytest.warns(UserWarning, match="only 1 sample"):
        rank_features(np.random.default_rng(0).normal(size=(50, 2)), y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rank_features(np.random.default_rng(0).normal(size=(50, 2)),
                      np.arange(50) % 2)
