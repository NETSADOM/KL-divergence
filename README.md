# Feature Selection with Symmetric KL Divergence

A feature selector that ranks features by how differently they are distributed in each class, measured with the
symmetric Kullback–Leibler (Jeffreys) divergence. Written with **numpy and pandas only**, it is:

* **verified** against scipy to ~10⁻¹⁴;
* **robust**: empty bins, constant columns, NaN/±inf and extreme outliers never produce NaN or inf;
* **fast**: fully vectorized, it scores 1,000 features × 50,000 rows in about 2.5 s;
* **benchmarked** against Mutual Information, the ANOVA F-test and the Kolmogorov–Smirnov test over 20 repeated
  splits, with significance tests.

It goes beyond a plain ranker in three ways: it chooses **how many features to keep** with a permutation test and a
false-discovery-rate cut, it supports **more than two classes**, and it works as a **data-drift monitor**: the
Population Stability Index used in model monitoring is exactly the same divergence.

---

## Contents

| Path | What it is |
|---|---|
| [`KL_feature_selection.ipynb`](KL_feature_selection.ipynb) | The main deliverable: executed notebook with all code, written analysis and outputs |
| [`kl_selector.py`](kl_selector.py) | The selector library (numpy + pandas only) |
| [`datasets.py`](datasets.py) | Dataset builders: planted synthetic data, Breast Cancer Wisconsin, Wine |
| [`tests/test_kl_selector.py`](tests/test_kl_selector.py) | 60 tests of the core selector |
| [`tests/test_extensions.py`](tests/test_extensions.py) | 25 tests of multi-class scoring, the permutation test and the drift report |
| [`tests/reference.py`](tests/reference.py) | Simple per-feature reference implementation (scipy), shared by the tests and the notebook |
| [`figures/`](figures/) | Every figure from the notebook as PNG (01–09) |
| [`requirements.txt`](requirements.txt) / [`requirements-lock.txt`](requirements-lock.txt) | Minimum versions / exact versions used for the notebook's numbers |

### Notebook map

| Section | Contents |
|---|---|
| §0 | Load and inspect the data; stratified train/test split (all scoring uses training rows only) |
| §1 | Worked examples: KL as extra coding cost, the biased-coin table (asymmetry, triangle inequality), the misaligned-binning trap |
| §2 | Why symmetric KL (Q1); what happens when Q(i) = 0 and how ε was chosen (Q2); equal-width vs quantile bins on skewed data (Q3) |
| §3 | Implementation; verification against scipy; edge cases; stress test; noise-floor sanity check and final rankings |
| §4 | Sensitivity to n_bins (5–100); benchmark vs MI, ANOVA, KS; where the methods disagree; redundancy filter |
| §5 | Written analysis and conclusions |
| §6 | Answers to the recap questions |
| §7 | Extensions: choosing k by permutation test, multi-class, drift monitoring |

---

## Installation and running

Requires Python ≥ 3.9. The notebook's numbers were produced with Python 3.12.10 and the versions in
`requirements-lock.txt` (numpy 2.5.3, pandas 3.0.1, scipy 1.17.1, scikit-learn 1.8.0, matplotlib 3.10.8).

```bash
pip install -r requirements-lock.txt     # exact versions (or: pip install -r requirements.txt)
python -m pytest -q                       # 85 tests, ~20 s
jupyter notebook KL_feature_selection.ipynb
```

Re-executing the whole notebook takes about 20 minutes; the repeated-split benchmarks dominate. All randomness is
seeded, so with the locked versions a re-run reproduces every number except timings.

---

## Usage

```python
from kl_selector import (drift_report, drop_redundant, noise_floor,
                         permutation_test, rank_features)

# 1. Rank features (training data only)
ranking = rank_features(X_train, y_train, n_bins=10)   # quantile bins, eps = 1e-3
print(ranking.head())             # columns: score (nats), rank, empty_bin_mass
print(noise_floor(y_train, 10))   # what a pure-noise feature scores on average

# 2. Take the top k without near-duplicates
top_k = drop_redundant(X_train, ranking, k=5, max_abs_corr=0.9)

# 3. Or let the data choose k: permutation p-values + Benjamini-Hochberg
test = permutation_test(X_train, y_train, n_bins=10, n_permutations=999,
                        alpha=0.05, seed=0)
chosen = list(test.index[test.selected])

# 4. After deployment: has the input distribution drifted?
report = drift_report(X_train, X_new, n_bins=10)   # psi, noise_level, p_value, q_value, drift
```

`y` may have any number of classes (two or more). `X` can be a DataFrame or an array; DataFrame column names are
kept in the output.

### API

| Function | Purpose |
|---|---|
| `estimate_distributions(feature, target, n_bins)` | Smoothed class PMFs `P`, `Q` of one feature on shared bin edges |
| `symmetric_kl(p, q)` | D(P‖Q) + D(Q‖P), vectorized over a whole `(n_features, n_bins)` matrix |
| `rank_features(X, y, n_bins)` | Score and rank every feature; reports `empty_bin_mass` |
| `kl_divergence(p, q)` | One-directional KL |
| `jensen_shannon(p, q)` | Bounded, smoothing-free alternative used as a cross-check |
| `bin_edges(X, n_bins)` | The shared (pooled) bin edges |
| `noise_floor(y, n_bins)` | Expected score of a pure-noise feature, (B−1)(1/n₀ + 1/n₁) |
| `drop_redundant(X, ranking, k)` | Top k from any ranking, skipping features with \|Spearman ρ\| > 0.9 to one already chosen |
| `permutation_test(X, y, n_bins)` | Permutation p-value per feature and a Benjamini–Hochberg selection |
| `drift_report(X_ref, X_new, n_bins)` | PSI per feature, its noise level and a permutation test for drift |

Common options: `strategy="quantile"` (default) or `"uniform"` (equal-width), `eps` (smoothing, default 10⁻³),
`divergence="symmetric_kl"` or `"jensen_shannon"`.

---

## How it works

1. **Shared bin edges.** For each feature, the edges come from the *pooled* values of all classes, so bin *i*
   covers the same value range for every class. Edges are equal-frequency (quantile) by default.
2. **Class histograms.** Each class's values are sorted once per block of features. On sorted data, "how many values
   fall below edge e" is a single position, found by a vectorized binary search over all features and edges at once.
   This needs d × (B−1) lookups instead of a search per cell, and it gives exactly
   `np.searchsorted(edges, x, side="right")` binning.
3. **Smoothing.** Counts → PMF → add ε to every bin → renormalize, so no bin is ever empty.
4. **Divergence.** D(P‖Q) + D(Q‖P) = Σ (Pᵢ − Qᵢ)(log Pᵢ − log Qᵢ), one vectorized line over the whole matrix.
   With K > 2 classes the score is the mean over all K(K−1)/2 class pairs.
5. **Missing values.** NaN and ±inf are ignored per feature. A constant feature puts every class in one bin and
   scores exactly 0.

**Permutation test.** Shuffling the labels does not change the pooled edges, so every value is binned once.
After that, each of the 999 permutations is a single `np.bincount`, so testing 28 features × 4,500 rows takes
about 1.4 s.

---

## Design decisions

| Decision | Why (evidence from the notebook) |
|---|---|
| **Symmetric KL**, not one direction | Class order is an arbitrary label encoding. On the planted data, forward KL ranks the bimodal feature 3rd and the variance feature 5th, and reverse KL swaps them, which changes the selected top-3 and top-4 sets. On the cancer data 26 of 30 ranks differ between directions. |
| **Shared edges from the pooled data** | With a separate histogram per class, a pure-noise feature scores about **5× higher** (0.20 vs 0.04 nats), because "bin 3" means a different range for each class. |
| **Quantile bins**, not equal-width | On the most skewed features (skew 5–11) equal-width bins put 83–99.6 % of samples in one bin. With 0.5 % extreme outliers a real 0.8-sd mean shift scores **0.002** with equal-width bins vs **0.620** with quantile bins. Quantile scores do not change under any monotone transform (log, scaling, ranks). |
| **ε = 10⁻³** | An empty bin adds about (empty-bin mass) × ln(1/ε), so ε sets the "price" of an empty bin (measured slope 1.020 = the mass). The ranking hardly depends on ε (signal-vs-noise AUC is flat from 10⁻¹² to 10⁻², and the ε-free Jensen–Shannon ranking agrees with Spearman 0.99–1.00), but the scale does. 10⁻³ prices an empty bin at ln 1000 ≈ 6.9 nats, a size the sample can support. `empty_bin_mass` is reported so this is visible. |
| **n_bins = 10** | A noise feature scores ≈ (B−1)(1/n₀ + 1/n₁), a bias that grows linearly with B. Rule: keep at least 10–20 samples of the smaller class per bin. |
| **Redundancy filter, \|ρ\| > 0.9** | Univariate scores fill the top k with near-copies; plain KL's cancer top 3 is three size measures (ρ 0.99–1.00) in 17 of 20 splits. Thresholds 0.8–0.95 give results within 0.003 AUC, and the filter is applied to every method. |

---

## Results

### Data

| Dataset | Rows | Features | Notes |
|---|---|---|---|
| Planted (synthetic) | 6,000 | 28 | 8 features with signal of a known type (mean, variance or shape difference, skew, outliers, a redundant copy) and 20 pure-noise features; 40 % class 1 |
| Breast Cancer Wisconsin | 569 | 50 | 30 real skewed features + 20 appended noise columns; 37 % malignant |
| Wine (multi-class) | 178 | 33 | 3 cultivars, 13 real features + 20 noise columns |

### Correctness and robustness

* **Matches scipy:** largest difference **7×10⁻¹⁵** over every feature of both datasets, both binnings, 2–100 bins,
  ε = 10⁻⁸ and 10⁻³ (requirement: 10⁻⁶). `symmetric_kl` alone on 10,000 random PMF pairs: 1.1×10⁻¹⁴.
* **Edge cases:** perfectly separable features (empty bins), constant and all-NaN columns, ±inf, 1e±300 magnitudes,
  heavy ties and extreme outliers all give finite scores; constant / all-NaN / single-bin give exactly 0. Invalid
  inputs (one class, missing labels, bad ε or n_bins, duplicate columns) raise clear errors.
* **Sanity check:** every planted signal feature scores 9.9–116× the noise floor and ranks 1–8; every noise feature
  scores at most 1.6× the floor.

### Speed (1,000 features × 50,000 rows, median of 5 runs)

| Variant | Time |
|---|---|
| `rank_features`, quantile bins | 2.5 s |
| `rank_features`, equal-width bins | 1.5 s |
| `rank_features`, 100 bins | 2.0 s |
| Per-feature numpy loop (same result) | 4.8 s |

The vectorized version is 1.9× faster and agrees with the loop to 4×10⁻¹⁷. Timings vary by machine.

### Sensitivity to n_bins (5 to 100)

* With quantile bins the planted top 8 is the same set at every bin count, and no noise feature ranks above 9th.
  On the cancer data the top 8 keeps 7 of 8 features and the best noise feature stays at rank 26–29.
* Equal-width bins are less stable and lose the outlier feature (a noise feature reaches rank 8).
* The trade-off is bias vs variance: too few bins blur shape differences; too many bins make histograms noisy and
  raise every score by the noise floor (B−1)(1/n₀ + 1/n₁), which the measured noise scores follow from 5 to 100 bins.

### Benchmark: test ROC-AUC, mean of 20 stratified splits

Planted data:

| Method | RF, k = 3 | RF, k = 5 | RF, k = 8 | LogReg, k = 3 | LogReg, k = 5 | LogReg, k = 8 |
|---|---|---|---|---|---|---|
| KL (ours) | 0.795 | 0.876 | 0.888 | 0.762 | 0.762 | 0.805 |
| KL + redundancy filter | 0.841 | 0.883 | 0.892 | 0.762 | 0.779 | 0.805 |
| Mutual Information | 0.800 | 0.876 | 0.887 | 0.762 | 0.762 | 0.798 |
| ANOVA F-test | 0.757 | 0.787 | 0.815 | 0.783 | 0.805 | 0.805 |
| KS test | 0.793 | 0.823 | 0.888 | 0.763 | 0.798 | 0.805 |
| Random k features | 0.622 | 0.653 | 0.710 | 0.591 | 0.589 | 0.669 |
| All 28 features | 0.882 | | | 0.804 | | |

Breast Cancer:

| Method | RF, k = 3 | RF, k = 5 | RF, k = 8 | LogReg, k = 3 | LogReg, k = 5 | LogReg, k = 8 |
|---|---|---|---|---|---|---|
| KL (ours) | 0.968 | 0.982 | 0.986 | 0.976 | 0.988 | 0.988 |
| KL + redundancy filter | 0.984 | 0.987 | 0.991 | 0.987 | 0.989 | 0.993 |
| Mutual Information | 0.972 | 0.982 | 0.985 | 0.978 | 0.988 | 0.988 |
| ANOVA F-test | 0.981 | 0.982 | 0.985 | 0.986 | 0.988 | 0.988 |
| KS test | 0.974 | 0.981 | 0.986 | 0.982 | 0.988 | 0.988 |
| Random k features | 0.862 | 0.926 | 0.971 | 0.876 | 0.931 | 0.970 |
| All 50 features | 0.990 | | | 0.988 | | |

F1 scores and standard deviations are in the notebook (§4.2). Differences are tested with the Nadeau–Bengio corrected
paired t-test, because the 20 test sets overlap.

* **Non-linear model (random forest), planted data:** KL's top 5 ties MI and beats ANOVA (0.876 vs 0.787, p < 0.001).
  KL's top 8 beats all 28 features (0.888 vs 0.882, p = 0.002). KL finds the equal-mean variance and shape features,
  which ANOVA cannot see.
* **Linear model, planted data:** ANOVA's top 5 beats KL's (0.805 vs 0.762, p < 0.001). A linear model cannot use
  variance or shape differences, so the slots KL spends on them are wasted.
* **Cancer:** every method reaches 0.98–0.99 with 5–8 features, equal to all 50 features within noise. Plain KL is
  worst at k = 3 (0.976 vs ANOVA 0.986, p = 0.04) because its top 3 are near-copies; with the redundancy filter no
  method differs significantly from any other.
* **Conclusion:** the best selector depends on what the downstream model can use. KL measures any distributional
  difference, which suits non-linear models; ANOVA measures exactly what a linear model can use.

| Feature type | KL | MI | ANOVA | KS |
|---|---|---|---|---|
| Mean shift | ✔ | ✔ (noisy when weak) | ✔ best | ✔ |
| Variance / shape, same mean | ✔ | ✔ | ✘ | partial |
| Heavy outliers | ✔ (quantile bins) | ✔ | ✘ | ✔ best |
| Weak signal, small n | ✔ | ✘ | ✔ | ✔ |
| Redundant copies | ✘ | ✘ | ✘ | ✘ (the filter fixes this for every method) |

### Extensions

**Choosing k automatically (§7.1).** `permutation_test` shuffles the labels 999 times to give each feature its own null
distribution, then selects with Benjamini–Hochberg at α = 0.05.

* Planted data: exactly the 8 signal features, none of the 20 noise features. 11 of the 20 noise features score above
  the analytic noise floor, which shows that the floor is a mean, not a threshold.
* Cancer: 27 of 30 real features, no noise.
* On 40 freshly generated planted datasets, **2.3 %** of selected features are noise (target ≤ 5 %), and 0 of 320
  signal features are missed.
* Classifiers trained on the automatic selection (+ filter) tie the best fixed k (k = 8, p = 0.48–0.96) and beat
  k = 3 in every setting. With a random forest on the planted data they beat all 28 features (0.892 vs 0.882,
  p < 0.001).

**More than two classes (§7.2).** The score is the mean symmetric KL over all class pairs; two-class scores are
unchanged. On Wine it selects 12 of 13 real features and no noise. Against MI and ANOVA no difference is significant
(all p ≥ 0.10). At k = 2 KL is lowest, because its usual pair (flavanoids + od280, ρ = 0.74) separates the same
cultivar twice.

**Drift monitoring (§7.3).** PSI = Σ (aᵢ − eᵢ) ln(aᵢ / eᵢ) is exactly the symmetric KL between a reference window
and a new window.

| New-window size | "PSI > 0.1" false alarms | "PSI > 0.25" false alarms | Permutation test false alarms |
|---|---|---|---|
| 50 rows | 85 % | 25 % | 0 % |
| 100 rows | 41 % | 0.4 % | 0 % |
| 200 rows | 4 % | 0 % | 0 % |
| ≥ 500 rows | 0 % | 0 % | ≤ 0.4 % |

The PSI of unchanged features matches (B−1)(1/n_ref + 1/n_new) at every window size, so the usual fixed thresholds
mostly measure the window size. On cancer data with three injected drifts (a unit change, a mean shift, a variance
change), the test flags exactly those three. The variance change is invisible to a t-test (p = 0.85).

---

## Requirements coverage

| Requirement | Where |
|---|---|
| Why symmetric KL; Q(i) = 0 and the choice of ε; equal-width vs quantile bins | §2 |
| `estimate_distributions`, `symmetric_kl`, `rank_features` in numpy + pandas only (no `scipy.stats.entropy`) | `kl_selector.py`, §3 |
| Match scipy within 10⁻⁶ (verification cell only) | §3.1, tests |
| No NaN/inf on empty bins, constant features, outliers | §3.2, tests |
| Stress test 1,000 features × 50,000 rows; vectorized; modular; docstrings; PEP 8 | §3.3; `pycodestyle` clean |
| Pure-noise sanity check; final ranking | §3.4 |
| n_bins from 5 to 100; plot rank shifts; explain the trade-off | §4.1, §5 |
| Compare with MI, ANOVA and KS; same split, classifier, seed and k; baselines (all features, k random); repeated splits; F1 and ROC-AUC | §4.2 |
| Where and why methods disagree | §4.3, §5 |
| Recap questions | §6 |

## Limitations

* Univariate: features that only matter together (e.g. XOR-like interactions) score near 0, and near-duplicates need
  the redundancy filter. With several classes it cannot tell whether two features separate the same classes.
* Histogram estimates carry a known upward bias (the noise floor), and for nearly separable features the score is
  dominated by the ε price of empty bins (reported as `empty_bin_mass`).
* The planted benchmark is designed to contain signals ANOVA cannot see, so it is not neutral; the real datasets are
  easy for every method. Claims about the "best" selector need more real data.
