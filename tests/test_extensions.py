"""Tests for the extensions: multi-class targets, the permutation test with
the Benjamini-Hochberg cut, and the PSI drift report."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import entropy, false_discovery_control

from kl_selector import (bin_edges, drift_report, noise_floor,
                         permutation_test, rank_features)
from kl_selector import _bh_qvalues
from tests.reference import reference_multiclass_score


@pytest.fixture(scope="module")
def multi():
    rng = np.random.default_rng(1)
    n, d = 1800, 12
    y = rng.integers(0, 3, n)
    X = rng.normal(size=(n, d))
    X[:, 0] += 0.8 * y
    X[:, 1] += 1.5 * (y == 2)
    X[:, 2] *= 1 + y
    X[::7, 3] = np.nan
    X[:, 4] = 5.0
    X[:, 5] = np.round(X[:, 5])
    return X, y


@pytest.mark.parametrize("strategy", ["quantile", "uniform"])
@pytest.mark.parametrize("n_bins", [2, 10, 31])
def test_multiclass_matches_scipy_reference(multi, strategy, n_bins):
    X, y = multi
    ours = rank_features(X, y, n_bins, strategy=strategy, chunk_size=5).score
    for j in range(X.shape[1]):
        assert ours[f"x{j}"] == pytest.approx(
            reference_multiclass_score(X[:, j], y, n_bins, strategy, 1e-3),
            abs=1e-9)


def test_multiclass_label_invariance(multi):
    X, y = multi
    a = rank_features(X, y).score
    b = rank_features(X, np.array(["c", "a", "b"])[y]).score
    pd.testing.assert_series_equal(a, b, check_exact=False, rtol=1e-12)


def test_multiclass_finds_the_signal(multi):
    X, y = multi
    r = rank_features(X, y)
    assert set(r.index[:3]) == {"x0", "x1", "x2"}
    assert r.score["x4"] == 0.0
    assert np.isfinite(r.score).all()


def test_multiclass_noise_floor():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 4, 4000)
    X = rng.normal(size=(4000, 300))
    sizes = np.bincount(y)
    expect = np.mean([9 * (1 / a + 1 / b) for i, a in enumerate(sizes)
                      for b in sizes[i + 1:]])
    assert noise_floor(y, 10) == pytest.approx(expect)
    mean_noise = rank_features(X, y, 10).score.mean()
    assert mean_noise == pytest.approx(expect, rel=0.1)


def test_two_classes_unchanged_by_multiclass_path():
    """A binary target goes through the same code; noise_floor keeps its
    closed form."""
    y = np.r_[np.zeros(30, int), np.ones(70, int)]
    assert noise_floor(y, 5) == pytest.approx(4 * (1 / 30 + 1 / 70))


@pytest.mark.parametrize("strategy", ["quantile", "uniform"])
@pytest.mark.parametrize("divergence", ["symmetric_kl", "jensen_shannon"])
def test_permutation_scores_equal_rank_features(multi, strategy, divergence):
    X, y = multi
    for target in (y, (y == 2).astype(int)):
        ranking = rank_features(X, target, 7, strategy=strategy,
                                divergence=divergence)
        test = permutation_test(X, target, 7, n_permutations=20,
                                strategy=strategy, divergence=divergence,
                                seed=0)
        pd.testing.assert_frame_equal(
            test[["score", "rank", "empty_bin_mass"]], ranking,
            check_exact=False, rtol=1e-12, atol=1e-15)


def test_permutation_p_values(multi):
    X, y = multi
    t = permutation_test(X, y, n_permutations=199, seed=0)
    assert t.p_value.between(1 / 200, 1).all()
    assert (t.loc[["x0", "x1", "x2"], "p_value"] == 1 / 200).all()
    assert t.loc["x4", "p_value"] == 1.0
    assert set(t.index[t.selected]) == {"x0", "x1", "x2"}
    again = permutation_test(X, y, n_permutations=199, seed=0)
    pd.testing.assert_frame_equal(t, again)


def test_permutation_controls_false_selections():
    """Global null: 40 pure-noise features over 30 data sets. BH at 0.05
    should select something in about 5% of them at most."""
    rng = np.random.default_rng(3)
    hits, all_p = 0, []
    for _ in range(30):
        X = rng.normal(size=(300, 40))
        y = rng.integers(0, 2, 300)
        t = permutation_test(X, y, n_permutations=199, seed=rng)
        hits += t.selected.any()
        all_p.append(t.p_value.to_numpy())
    assert hits <= 4
    all_p = np.concatenate(all_p)
    assert abs((all_p <= 0.05).mean() - 0.05) < 0.02
    assert abs(all_p.mean() - 0.5) < 0.04


def test_bh_matches_scipy():
    p = np.random.default_rng(4).random(200) ** 3
    np.testing.assert_allclose(_bh_qvalues(p), false_discovery_control(p))


@pytest.mark.parametrize("kwargs", [{"n_permutations": 0}, {"alpha": 0},
                                    {"alpha": 1.5}, {"divergence": "x"}])
def test_permutation_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        permutation_test(np.arange(12.0).reshape(6, 2), [0, 1] * 3, 2,
                         **kwargs)


def _windows(seed=5, n_ref=3000, n_new=800):
    rng = np.random.default_rng(seed)
    cols = ["stable_a", "stable_b", "shifted", "rescaled", "wider"]
    ref = pd.DataFrame(rng.lognormal(0, 1, (n_ref, 5)), columns=cols)
    new = pd.DataFrame(rng.lognormal(0, 1, (n_new, 5)), columns=cols)
    new["shifted"] *= 1.3
    new["rescaled"] = new["rescaled"] / 10
    new["wider"] = rng.lognormal(0, 1.4, n_new)
    return ref, new


def test_psi_matches_manual_definition():
    ref, new = _windows()
    rep = drift_report(ref, new, n_permutations=19, seed=0)
    for c in ref:
        e = bin_edges(ref[[c]], 10)[:, 0]

        def pmf(v):
            k = np.bincount(np.searchsorted(e[1:-1], v, "right"),
                            minlength=10) / len(v) + 1e-3
            return k / k.sum()
        a, b = pmf(ref[c]), pmf(new[c])
        assert rep.psi[c] == pytest.approx(entropy(a, b) + entropy(b, a),
                                           abs=1e-12)
        assert rep.psi[c] == pytest.approx(np.sum((b - a) * np.log(b / a)))


def test_drift_detects_the_drifted_features():
    """Over 10 independent window pairs: every drifted feature is always
    flagged; the two stable ones are flagged rarely (chance alone)."""
    false_alarms = 0
    for seed in range(10):
        ref, new = _windows(seed=seed)
        rep = drift_report(ref, new, n_permutations=499, seed=seed)
        flagged = set(rep.index[rep.drift])
        assert {"shifted", "rescaled", "wider"} <= flagged
        false_alarms += len(flagged & {"stable_a", "stable_b"})
        assert rep.psi["rescaled"] > 0.25
    assert false_alarms <= 2
    assert rep.noise_level.iloc[0] == pytest.approx(9 * (1 / 3000 + 1 / 800))


def test_small_window_psi_is_mostly_noise():
    """Same distribution, 50-row window: PSI sits near (B-1)(1/n_ref+1/n_new)
    and the 0.1 rule flags features that did not drift; the test does not."""
    rng = np.random.default_rng(6)
    ref = pd.DataFrame(rng.normal(size=(5000, 30)))
    new = pd.DataFrame(rng.normal(size=(50, 30)))
    rep = drift_report(ref, new, n_permutations=199, seed=0)
    assert rep.psi.mean() == pytest.approx(rep.noise_level.iloc[0], rel=0.25)
    assert (rep.rule_of_thumb != "stable").mean() > 0.3
    assert rep.drift.sum() == 0


def test_drift_column_mismatch_raises():
    ref, new = _windows()
    with pytest.raises(ValueError):
        drift_report(ref, new[new.columns[::-1]])
