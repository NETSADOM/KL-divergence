"""Datasets for the notebook: planted synthetic data, cancer and wine with
appended pure-noise columns."""

from __future__ import annotations

import numpy as np
import pandas as pd

PLANTED_TRUTH = {
    "mean_shift_strong": "mean shift (1.0 sd)",
    "mean_shift_medium": "mean shift (0.5 sd)",
    "mean_shift_weak": "mean shift (0.25 sd)",
    "redundant_copy": "near-copy of mean_shift_strong",
    "variance_shift": "same mean, sd 1 vs 2",
    "bimodal_vs_normal": "same mean, one hump vs two",
    "skewed_scale_shift": "lognormal, class 1 scaled x1.6",
    "outlier_mean_shift": "mean shift (0.8 sd) + 0.5% huge outliers",
}


def make_planted(
        n: int = 6000,
        n_gauss_noise: int = 8,
        n_skewed_noise: int = 6,
        n_uniform_noise: int = 4,
        seed: int = 0):
    """Two-class synthetic data with planted signal and noise; returns (X,
    y, kind)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)
    f = {}
    f["mean_shift_strong"] = rng.normal(1.0 * y, 1.0)
    f["mean_shift_medium"] = rng.normal(0.5 * y, 1.0)
    f["mean_shift_weak"] = rng.normal(0.25 * y, 1.0)
    f["redundant_copy"] = f["mean_shift_strong"] + rng.normal(0, 0.3, n)
    f["variance_shift"] = rng.normal(0.0, 1.0 + y)
    two_humps = rng.choice([-1.2, 1.2], n) + rng.normal(0, 0.45, n)
    f["bimodal_vs_normal"] = np.where(y == 1, two_humps, rng.normal(0, 1.3, n))
    f["skewed_scale_shift"] = rng.lognormal(0.0, 1.0, n) * (1 + 0.6 * y)
    x = rng.normal(0.8 * y, 1.0)
    spikes = rng.random(n) < 0.005
    x[spikes] *= 1_000.0
    f["outlier_mean_shift"] = x

    for i in range(n_gauss_noise):
        f[f"noise_gauss_{i}"] = rng.normal(0, 1, n)
    for i in range(n_skewed_noise):
        f[f"noise_skewed_{i}"] = rng.lognormal(0, 1.2, n)
    for i in range(n_uniform_noise):
        f[f"noise_uniform_{i}"] = rng.uniform(-3, 3, n)
    f["noise_discrete"] = rng.integers(0, 4, n).astype(float)
    f["constant"] = np.full(n, 7.0)

    X = pd.DataFrame(f)
    kind = pd.Series({c: ("signal" if c in PLANTED_TRUTH else "noise")
                     for c in X}, name="kind")
    return X, pd.Series(y, name="target"), kind


def load_cancer_noisy(
        n_gauss_noise: int = 10,
        n_skewed_noise: int = 10,
        seed: int = 0):
    """Breast Cancer Wisconsin plus noise columns; y = 1 is malignant.
    Returns (X, y, kind)."""
    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer(as_frame=True)
    X = data.data.copy()
    X.columns = [c.replace(" ", "_") for c in X.columns]
    y = (1 - data.target).rename("malignant")
    rng = np.random.default_rng(seed)
    n = len(X)
    for i in range(n_gauss_noise):
        X[f"noise_gauss_{i}"] = rng.normal(0, 1, n)
    for i in range(n_skewed_noise):
        X[f"noise_skewed_{i}"] = rng.lognormal(0, 1.2, n)
    kind = pd.Series({c: ("noise" if c.startswith("noise_")
                     else "real") for c in X}, name="kind")
    return X, y, kind


def load_wine_noisy(
        n_gauss_noise: int = 10,
        n_skewed_noise: int = 10,
        seed: int = 0):
    """UCI Wine (3 classes) plus noise columns. Returns (X, y, kind)."""
    from sklearn.datasets import load_wine

    data = load_wine(as_frame=True)
    X = data.data.copy()
    X.columns = [c.replace("/", "_") for c in X.columns]
    y = data.target.rename("cultivar")
    rng = np.random.default_rng(seed)
    n = len(X)
    for i in range(n_gauss_noise):
        X[f"noise_gauss_{i}"] = rng.normal(0, 1, n)
    for i in range(n_skewed_noise):
        X[f"noise_skewed_{i}"] = rng.lognormal(0, 1.2, n)
    kind = pd.Series({c: ("noise" if c.startswith("noise_")
                     else "real") for c in X}, name="kind")
    return X, y, kind
