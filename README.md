# Feature Selection with Symmetric KL Divergence

iCog AI Internship: KL Divergence assignment (deck slides 12–22). A vectorized symmetric-KL feature selector
written with **numpy and pandas only**, verified against scipy, stress-tested, and benchmarked against Mutual
Information, the ANOVA F-test and the KS test.

## Contents

| File | What it is |
|---|---|
| [`KL_feature_selection.ipynb`](KL_feature_selection.ipynb) | **The submission.** Executed notebook with all outputs: worked examples, Part 1 written answers, Part 2 implementation and verification, Part 3 sensitivity and benchmark, analysis, recap answers |
| [`kl_selector.py`](kl_selector.py) | The selector: `estimate_distributions`, `symmetric_kl`, `rank_features`, plus `kl_divergence`, `bin_edges`, `noise_floor`, `jensen_shannon`, `drop_redundant`. numpy + pandas only |
| [`datasets.py`](datasets.py) | Planted synthetic dataset (known ground truth) and Breast Cancer Wisconsin + appended pure-noise columns |
| [`tests/`](tests/) | 61 pytest checks: scipy match, edge cases, label-swap and monotone-transform invariance, noise floor, redundancy filter, input validation. `tests/reference.py` is the per-feature reference shared with the notebook |
| [`figures/`](figures/) | Every plot from the notebook as PNG |

## Quick start

Python ≥ 3.9. The notebook's numbers were produced with the exact versions in
[`requirements-lock.txt`](requirements-lock.txt) (Python 3.12.10).

```bash
pip install -r requirements-lock.txt        # or requirements.txt for minimum versions
python -m pytest -q                          # 61 tests, ~5-15 s
jupyter notebook KL_feature_selection.ipynb  # full run ~15 min (the 20-split benchmark dominates)
```

```python
from kl_selector import drop_redundant, noise_floor, rank_features
ranking = rank_features(X_train, y_train, n_bins=10)        # quantile bins, eps = 1e-3 (the defaults)
print(ranking.head(), noise_floor(y_train, 10))            # scores should sit well above the floor
top_k = drop_redundant(X_train, ranking, k=5, max_abs_corr=0.9)
```

## Design decisions (justified in the notebook)

* **Symmetric KL (Jeffreys)**: class order is arbitrary label encoding. One-directional KL swaps the ranks of
  variance-type and bimodal-type features depending on it, which changes the selected top-3 and top-4 sets (Part 1, Q1).
* **Shared edges from the pooled data**: with per-class edges a pure-noise feature scored ~5× higher (worked example 2).
* **Quantile (equal-frequency) bins**: on skewed data equal-width bins put 83–99.6% of samples in one bin. One outlier
  wipes out a genuine 0.8-sd shift (score 0.002 vs 0.62). Quantile scores are invariant to monotone transforms (Q3).
* **ε = 10⁻³** (the library default): with an empty bin the score grows exactly like (empty-bin mass) × ln(1/ε).
  The ranking is insensitive to ε and agrees with ε-free Jensen–Shannon (Spearman ≥ 0.99); the scale is not. Even at
  10⁻³ the top cancer scores are mostly the empty-bin price, so `rank_features` reports `empty_bin_mass` (Q2).
* **n_bins = 10**: a noise feature scores ≈ (B−1)(1/n₀+1/n₁), a bias that grows linearly with B (confirmed from 5 to 100
  bins). Keep ≥ 10–20 samples of the smaller class per bin.
* **Redundancy filter**: univariate scores fill the top-k with near-copies; skipping features with |ρ| > 0.9 to an
  already chosen one helps every method that does this. Applied to all methods in the benchmark.

## Key results

Benchmark: 20 stratified splits; differences tested with the Nadeau–Bengio corrected paired t-test.

| | |
|---|---|
| Match with scipy | max difference **7×10⁻¹⁵** (requirement: 10⁻⁶), all features, both binnings, 2–100 bins, ε = 10⁻⁸ and 10⁻³ |
| Edge cases | empty bins, constant, all-NaN, ±inf, 1e±300 magnitudes, ties, outliers: always finite, never NaN |
| Stress test | 1,000 features × 50,000 rows in **~2.6 s** (quantile, median of 5) / ~1.7 s (equal-width); **1.8×** faster than a per-feature numpy loop, identical scores. Timings vary by machine |
| Sanity | planted data, quantile bins: all 8 signal features rank 1–8 and every noise feature ranks below them, at every bin count 5–100 |
| Planted, random forest | KL top-5 ROC-AUC **0.876** = MI 0.876 > KS 0.823 > ANOVA 0.787 (KL vs ANOVA p < 0.001). KL top-8 beats all 28 features (0.888 vs 0.882, p = 0.002) |
| Planted, logistic regression | ANOVA top-5 0.805 > KL 0.762 (p < 0.001): a linear model cannot use the shape features KL finds |
| Cancer (the neutral test) | all methods ≈ 0.98–0.99 with 5–8 features, the same as all 50 within noise. Plain KL is worst at k = 3 (0.976 vs ANOVA 0.986, p = 0.04): its top 3 are near-copies (ρ ≥ 0.99) |
| Redundancy filter | significant gains for KL, MI and KS on planted (RF, k = 3: +0.046 / +0.046 / +0.017). With the filter on every method, KL ties MI on planted and ties every method on cancer (no significant difference). Thresholds 0.8–0.95 give essentially the same results (within 0.003) |

**Limitations**: binary targets only; univariate (misses interactions); the planted data are built to contain signals
ANOVA cannot see, and the only real dataset is easy. "Best selector" claims need more real data.

## Thursday presentation outline (12–15 min + 5–8 min Q&A)

1. **Why (1 min)**: comparing distributions in feature selection, drift, VAEs, RLHF.
2. **Theory (3 min)**: coding interpretation (0.25 bits), coin table: asymmetry and triangle-inequality failure;
   why Jeffreys is still not a metric but is fine for ranking.
3. **Three traps (3 min)**: misaligned bins (live demo), empty bins and the ln(1/ε) law, equal-width on skewed data
   or outliers.
4. **Implementation (2 min)**: shared quantile edges → sort per class → vectorized binary search for counts → smoothing →
   `(P−Q)(log P − log Q)`. Live: scipy verification cell and stress test.
5. **Sensitivity (2 min)**: rankings stable 5–100 bins with quantile bins; the noise floor (B−1)(1/n₀+1/n₁).
6. **Benchmark (3 min)**: RF vs logistic regression flip; what each method can and cannot see; the redundancy filter
   helps everyone; what the significance tests do and do not support.
7. **Takeaways (1 min)**: pick the selector by what the downstream model can use; always check the noise floor and
   the empty-bin mass.

Likely Q&A topics are answered in notebook §6 (recap questions) and §5 (analysis).
