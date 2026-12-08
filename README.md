# Feature Selection with Symmetric KL Divergence

iCog AI Internship: KL Divergence assignment (deck slides 14–22). A vectorized symmetric-KL feature selector
written with **numpy and pandas only**, verified against scipy, stress-tested, and benchmarked against Mutual
Information, the ANOVA F-test and the KS test.

## Contents

| File | What it is |
|---|---|
| [`KL_feature_selection.ipynb`](KL_feature_selection.ipynb) | **The submission.** Executed notebook with all outputs: worked examples, Part 1 written answers, Part 2 implementation and verification, Part 3 sensitivity and benchmark, analysis, recap answers |
| [`kl_selector.py`](kl_selector.py) | The selector: `estimate_distributions`, `symmetric_kl`, `rank_features` (+ `kl_divergence`, `bin_edges`). numpy + pandas only |
| [`datasets.py`](datasets.py) | Planted synthetic dataset (known ground truth) and Breast Cancer Wisconsin + appended pure-noise columns |
| [`tests/test_kl_selector.py`](tests/test_kl_selector.py) | 31 pytest checks: scipy match, edge cases, label-swap invariance, monotone-transform invariance, input validation |
| [`figures/`](figures/) | Every plot from the notebook as PNG |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                       # 31 tests, ~5 s
jupyter notebook KL_feature_selection.ipynb   # full run ~10 min (the 20-split benchmark dominates)
```

```python
from kl_selector import rank_features
ranking = rank_features(X_train, y_train, n_bins=10, strategy="quantile", eps=1e-3)
top_k = ranking.index[:5]
```

## Design decisions (justified in the notebook)

* **Symmetric KL (Jeffreys)**: class order is arbitrary label encoding. One-directional KL swaps the ranks of
  variance-type and bimodal-type features depending on it (Part 1, Q1).
* **Shared edges from the pooled data**: with per-class edges a pure-noise feature scored ~5× higher (worked example 2).
* **Quantile (equal-frequency) bins**: on skewed data equal-width bins put 83–99.6% of samples in one bin. One outlier
  wipes out a genuine 0.8-sd shift (score 0.002 vs 0.62). Quantile scores are invariant to monotone transforms (Q3).
* **ε = 10⁻³**: with an empty bin the score grows exactly like (empty-bin mass) × ln(1/ε). At the handout's 10⁻⁸ the
  top cancer score was essentially all ε. The ranking is insensitive to ε, the scale is not (Q2).
* **n_bins = 10**: a noise feature scores ≈ (B−1)(1/n₀+1/n₁), a bias that grows linearly with B (confirmed from 5 to 100
  bins). Keep ≥ 10–20 samples of the smaller class per bin.
* **Redundancy filter**: univariate scores fill the top-k with near-copies, so skipping features with |ρ| > 0.9 to an
  already chosen one gave the biggest gain in the benchmark.

## Key results

| | |
|---|---|
| Match with scipy | max difference **7×10⁻¹⁵** (requirement: 10⁻⁶), all features, both binnings, 2–100 bins |
| Edge cases | empty bins, constant, all-NaN, ±inf, 1e±300 magnitudes, ties, outliers: always finite, never NaN |
| Stress test | 1,000 features × 50,000 rows in **~2–2.6 s** (quantile) / ~1.5 s (equal-width), about 2× faster than a per-feature numpy loop (exact timing varies by run), identical scores |
| Sanity | planted data: all 8 signal features rank 1–8 and every noise feature ranks below them, at every bin count 5–100 |
| Benchmark (planted, random forest, k = 5) | ROC-AUC KL **0.876** = MI 0.876 > KS 0.823 > ANOVA 0.787. KL top-8 (0.888) ≥ all 28 features (0.882) |
| Benchmark (planted, logistic regression, k = 5) | ANOVA 0.805 > KL 0.762: a linear model cannot use the shape features KL finds |
| Cancer | all methods ≈ 0.98–0.99 ROC-AUC with 5–8 features. At k = 3 plain KL picks three near-identical size features (ρ = 0.995) and scores lowest (0.976) |
| **KL + redundancy filter** (skip abs(ρ) > 0.9) | best selector overall: cancer k = 3 **0.987**, k = 8 **0.993** (> all 50 features, 0.988). Planted RF k = 3 **0.841** (plain KL 0.795), k = 8 0.892 (> all 28, 0.882) |

## Thursday presentation outline (12–15 min + 5–8 min Q&A)

1. **Why (1 min)**: comparing distributions in feature selection, drift, VAEs, RLHF.
2. **Theory (3 min)**: coding interpretation (0.25 bits), coin table: asymmetry and triangle-inequality failure;
   why Jeffreys is still not a metric but is fine for ranking.
3. **Three traps (3 min)**: misaligned bins (live demo), empty bins and the ln(1/ε) law, equal-width on skewed data
   or outliers.
4. **Implementation (2 min)**: shared quantile edges → sort per class → vectorized binary search for counts → smoothing →
   `(P−Q)(log P − log Q)`. Live: scipy verification cell and stress test.
5. **Sensitivity (2 min)**: rankings stable 5–100 bins with quantile bins; the noise floor (B−1)(1/n₀+1/n₁).
6. **Benchmark (3 min)**: RF vs logistic regression flip; what each method can and cannot see; redundancy filter
   (best result: 0.993 AUC with 8 of 50 features).
7. **Takeaways (1 min)**: pick the selector by what the downstream model can use; always check the noise floor.

Likely Q&A topics are answered in notebook §6 (recap questions) and §5 (analysis).
