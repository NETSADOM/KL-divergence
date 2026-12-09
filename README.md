# Feature Selection with Symmetric KL Divergence

iCog AI Internship · KL Divergence assignment. A vectorized symmetric-KL feature selector in **numpy and pandas
only**, verified against scipy, stress-tested, and benchmarked against Mutual Information, the ANOVA F-test and KS.
Extensions beyond the brief: automatic choice of k, more than two classes, and drift monitoring (notebook §7).

| File | Contents |
|---|---|
| [`KL_feature_selection.ipynb`](KL_feature_selection.ipynb) | **The submission**: executed notebook with code, written analysis and all outputs |
| [`kl_selector.py`](kl_selector.py) | `estimate_distributions`, `symmetric_kl`, `rank_features` + helpers and extensions (numpy + pandas only) |
| [`datasets.py`](datasets.py) | Planted synthetic data (known truth); Breast Cancer and Wine with appended noise columns |
| [`tests/`](tests/) | 85 pytest checks (scipy match, edge cases, invariances, extensions) |
| [`figures/`](figures/) | Every notebook plot as PNG |

## Quick start

```bash
pip install -r requirements-lock.txt        # exact versions behind the notebook's numbers (Python 3.12.10)
python -m pytest -q                          # 85 tests, ~20 s
jupyter notebook KL_feature_selection.ipynb  # full run ~20 min
```

```python
from kl_selector import drift_report, drop_redundant, noise_floor, permutation_test, rank_features
ranking = rank_features(X_train, y_train, n_bins=10)              # quantile bins, eps = 1e-3
top_k = drop_redundant(X_train, ranking, k=5, max_abs_corr=0.9)   # skip near-duplicates
test = permutation_test(X_train, y_train, n_bins=10, seed=0)      # p-values + FDR cut: test.selected
report = drift_report(X_train, X_new, n_bins=10)                  # PSI per feature, with a significance test
```

## Assignment checklist

| Requirement | Where |
|---|---|
| **Part 1** Q1 why symmetric KL · Q2 Q(i) = 0 and ε · Q3 equal-width vs quantile bins | §2 |
| **Part 2** `estimate_distributions`, `symmetric_kl` (no scipy), `rank_features`; scipy match within 10⁻⁶ | §3, §3.1 |
| **Part 3** n_bins 5–100 sensitivity with plots and the bin-count trade-off | §4.1, §5 |
| **Part 3** benchmark vs MI, ANOVA and KS; classifier on each top-k; F1 / ROC-AUC | §4.2–4.4 |
| Workflow 1–2: inspect, stratified split, train-only scoring | §0 |
| Workflow 3–5: implement, verify (no NaN/inf), noise sanity check, final ranking | §3.1–3.4 |
| Workflow 6–10 and fairness checklist: same split / classifier / seed / k, baselines (all features, k random), 20 splits, mean ± sd | §4 |
| Analysis questions: top features and agreement, n_bins effect, ranking vs classifier, disagreements | §5 |
| Recap questions 1–4 | §6 |

## Rubric evidence

| Criterion (points) | Evidence |
|---|---|
| **Implementation & edge cases (30)** | Max difference from scipy **7×10⁻¹⁵**: all features, both binnings, 2–100 bins, ε = 10⁻⁸ and 10⁻³. Shared edges from pooled data. Empty bins, constant, all-NaN, ±inf, 1e±300 values, ties and outliers always give finite scores |
| **Code quality & efficiency (15)** | Fully vectorized (sort + vectorized binary search, no per-feature loop). **1,000 features × 50,000 rows in ~2.3 s**, 2.3× faster than a per-feature numpy loop. Modular, docstrings, PEP 8 clean (pycodestyle), 85 tests |
| **Experimental depth (25)** | n_bins sweep 5–100, both binnings. Benchmark: 4 methods × 3 values of k × 2 classifiers × 20 splits, with the Nadeau–Bengio corrected t-test. ε, binning and filter threshold each justified by an experiment |
| **Conceptual understanding (15)** | Asymmetry and triangle-inequality failure (coin table, §1.2); the noise-floor bias (B−1)(1/n₀+1/n₁) as the bin bias–variance trade-off; the ln(1/ε) empty-bin law (§2 Q2) |
| **Communication (15)** | Presentation outline below; likely questions answered in §5 and §6 |

## Design decisions

* **Symmetric KL:** class order is arbitrary. One-directional KL swaps variance-type and bimodal-type features and
  changes the selected top-3 set.
* **Shared pooled edges:** with per-class edges a pure-noise feature scores ~5× higher.
* **Quantile bins:** on skewed data equal-width bins put 83–99.6 % of samples in one bin, and one outlier wipes out a
  real 0.8-sd shift. Quantile scores are invariant to monotone transforms.
* **ε = 10⁻³:** the ranking hardly depends on ε (it matches ε-free Jensen–Shannon, Spearman ≥ 0.99), but the scale
  grows as (empty-bin mass) × ln(1/ε), so `rank_features` reports `empty_bin_mass`.
* **n_bins = 10:** at least 10–20 samples of the smaller class per bin.
* **Redundancy filter (|ρ| > 0.9):** applied to every method in the benchmark.

## Key results

| | |
|---|---|
| Sanity | Planted data: all 8 signal features rank 1–8 at every bin count from 5 to 100 |
| Planted, random forest | KL top-5 ROC-AUC **0.876** = MI 0.876 > KS 0.823 > ANOVA 0.787 (p < 0.001). KL top-8 beats all 28 features (p = 0.002) |
| Planted, logistic regression | ANOVA top-5 0.805 > KL 0.762: a linear model cannot use the shape features KL finds |
| Cancer (neutral test) | All methods ≈ 0.98–0.99 with 5–8 features. With the redundancy filter no method differs significantly |
| Choosing k (§7.1) | A permutation test with a Benjamini–Hochberg cut selects exactly the 8 planted signals and no noise. It ties the best fixed k |
| Multi-class (§7.2) | Wine, 3 classes: 12 of 13 real features selected, no noise. Ties MI and ANOVA |
| Drift (§7.3) | PSI = symmetric KL. The usual "PSI > 0.1" rule flags 85 % of unchanged features on 50-row windows; the permutation test flags ≈ 0 % |

**Limitations:** univariate (misses interactions); the planted data are built to show what ANOVA cannot see; the real
datasets are easy.

## Presentation outline (12–15 min + 5–8 min Q&A)

1. **Why (1 min):** comparing distributions in feature selection and drift.
2. **Theory (2 min):** the coding interpretation, the coin table, asymmetry, the triangle inequality.
3. **Three traps (3 min):** misaligned bins (live demo), empty bins and ε, equal-width bins on skewed data.
4. **Implementation (2 min):** shared edges → sorted counts → smoothing → `(P−Q)(log P − log Q)`. Live: scipy check
   and stress test.
5. **Sensitivity (2 min):** stable rankings from 5 to 100 bins; the noise floor.
6. **Benchmark (2 min):** RF vs logistic regression; what each method sees; the redundancy filter.
7. **Extensions (2 min):** automatic k (figure 08) and PSI false alarms (figure 09).
8. **Takeaways (1 min):** match the selector to the model; check the noise floor and `empty_bin_mass`.
