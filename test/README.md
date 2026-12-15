# Experimental settings

[arXiv:2504.09648](https://arxiv.org/abs/2504.09648) · [Reproduction commands](../README.md#reproduction) · [Saved results](../README.md#results) · [Supplementary source](../supplement/ex_supplement.tex)

[Table 1](#table-1) · [Figure 1](#figure-1) · [Figure 2](#figure-2) · [Table 2 and Figure 3](#table-2-and-figure-3) · [Baseline iterations](#baseline-iterations) · [Figures SM1–SM2](#figures-sm1-and-sm2) · [Table SM1](#table-sm1) · [SM4 checks](#additional-checks)

Each experiment links to its trial records. Ranges give the observed minimum and maximum. **At cap** is the fraction of fits that reached the iteration limit. We included all such fits in the results.

Run `python test/report.py` from the repository root to [recompute the main comparisons](report.py) from the saved trials and video pixel counts.

## Estimator and reporting conventions

[Algorithm 4.1](../src/ransac_plus.py) starts with two columns and doubles the batch size until the median residual on the remaining observations is at most the threshold below. It returns a basis for the accepted span. Its dimension can be smaller than the batch size when the sampled columns are linearly dependent.

```math
\eta_1 = C\sqrt{\mathrm{tr}(\Sigma_\xi)}, \qquad \hat{r} = \mathrm{rank}(X_B).
```

Algorithm 4.2 samples columns uniformly without replacement within each batch. Batches are independent. For a projected batch of size B, [the code](../src/ransac_plus.py) compares the normalized singular values below with the threshold in (4.6).

```math
s_{k,j} = \frac{\sigma_k(\widehat X_j)}{\sqrt B}, \qquad
s_{k,j}^2 = \lambda_k\!\left(\frac{1}{B}\widehat X_j\widehat X_j^\top\right).
```

It selects the smallest admissible rank and keeps the first batch minimizing the next singular value. All two-stage experiments use this rule, including those with capped budgets and estimated noise inputs.

The default sampling rule follows (4.4)–(4.5). In the two-stage experiments we set δ = 0.01 and use a minimum batch size of 1 unless specified otherwise. Given n observations and corruption fraction ε, we choose the batch size B and the smallest positive draw count T satisfying

```math
B = \max\{B_{\min},\lceil C'\hat r\rceil\}, \quad
m = \lfloor n\epsilon \rfloor, \quad
p_B = \frac{\binom{n-m}{B}}{\binom{n}{B}}, \quad
(1-p_B)^T \leq \delta.
```

Here p<sub>B</sub> is the probability of drawing an all-inlier batch. We limit T to the cap for each experiment and report the actual draw count. A clean draw alone does not guarantee recovery. We chose C, C′ and n empirically, outside the theoretical regime in some experiments.

**Iteration counts.** Each RANSAC+ iteration in Stage 2 draws one batch of B columns. In each classical RANSAC iteration, we draw columns without replacement until they span the supplied rank, then score that candidate subspace on all n observations. `sample_size_counts` records how many candidates used each sample size.

In the two-stage records, `coarse_batches` lists the Stage 1 batch sizes and `coarse_rank` gives the dimension of the accepted span. The Stage 2 draw count is `plus_trials` in Table 1, `hypotheses` in Figure 1 and Table 2, and `draws` in the sensitivity study. `cap_reached` indicates that the count equaled the cap. The sensitivity study also records `cap_binding` when the target exceeded the cap.

**Subspace error** is the spectral norm of the difference between the estimated and true orthogonal projectors. It equals one for unequal ranks. We count a noiseless recovery as exact if the error is below 10⁻⁷. Table 1 uses a stricter cutoff of 10⁻¹⁰ for boldface. SM1 counts how often the final rank is correct.

## Main synthetic model

[synthetic.py](synthetic.py) generates orthogonal inlier and outlier subspaces by Gaussian QR factorization. Table 1 and Figures 1–2 share the following model, with the panel-specific changes listed under [Figure 1](#figure-1).

| Parameter | Value |
|---|---|
| Observations and ambient dimension | n = 500, d = 100 |
| Inlier covariance | Rank 10 with nine eigenvalues of 1 and one of 0.25 |
| Outlier covariance | Rank 2 with both nonzero eigenvalues equal to 5 |
| Additive noise | Independent Gaussian noise with variance σ²/d per coordinate, or zero in noiseless trials |

We draw independent centered Gaussian observations in each subspace. A uniform permutation determines which columns to replace. We add noise to all columns after replacement. All methods receive the same observations within a trial.

We selected these spectra as a **stress test**. In separate pilot trials, we looked for large errors from STE, FMS, GGD and RandomizedFind (RF) and checked RANSAC+ rank recovery and error under Gaussian noise. The results describe this choice of spectra.

### Table 1

[Script](table1.py) · [LaTeX table](results/table1.tex) · [Trial records](results/table1.json)

Table 1 reports the median projector error over **20 independent noiseless trials** per corruption level. We use seed 731147 and stream 4. Rates within a trial share clean data, outliers and replacement order. Methods receive distinct random streams keyed by trial and replacement count.

Both RANSAC methods have a cap of 200,000 iterations. **Classical RANSAC** receives rank 10, uses an angular tolerance of 10⁻⁷ radians and stops at a strict majority. It drew 10–28 columns per candidate and tested 1–513 candidates per fit (0/180 at the cap).

**RANSAC+** uses zero noise inputs, C = 1, C′ = min{1/(1 − 2ε), 2.55} and a minimum batch size of 26. The last five columns refer to RANSAC+. Parentheses give the number of fits accepting each Stage 1 batch size.

| Corruption | RANSAC iterations | Stage 1 size (fits) | Stage 2 size B | Draws T | At cap | Exact recoveries |
|---:|---:|---|---:|---:|---:|---:|
| 0% | 1 | 16 (20) | 26 | 1 | 0/20 | 20/20 |
| 5% | 1–4 | 16 (20) | 26 | 16 | 0/20 | 20/20 |
| 10% | 1–8 | 16 (20) | 26 | 75 | 0/20 | 20/20 |
| 15% | 1–26 | 16 (20) | 26 | 353 | 0/20 | 20/20 |
| 20% | 1–39 | 16 (19), 32 (1) | 26 | 1,802 | 0/20 | 20/20 |
| 25% | 1–34 | 16 (18), 32 (2) | 26 | 10,223 | 0/20 | 20/20 |
| 30% | 1–119 | 16 (15), 32 (5) | 30 | 200,000 | 20/20 | 17/20 |
| 35% | 7–363 | 16 (14), 32 (6) | 31 | 200,000 | 20/20 | 2/20 |
| 40% | 4–513 | 16 (11), 32 (9) | 31 | 200,000 | 20/20 | 0/20 |

In all 60 capped RANSAC+ fits, Stage 1 captured the joint 12-dimensional space. The [SM4 diagnostic](supplement_accuracy.py) replays the original draws and uses the replacement labels only after fitting. The [records](../supplement/accuracy.json) give the number of clean draws and the smallest inlier count in each run.

At 40% corruption, only two trials included an all-inlier batch. These same trials also contained batches with just seven and six inliers, respectively. Since the outliers span at most two dimensions, those batches had rank at most nine and eight. In the noiseless case, Stage 2 selects a batch of minimum rank, so it passed over the rank-ten all-inlier batch in both trials. The cap alone therefore cannot explain the failures.

The other methods also receive rank ten. The data span at most 12 dimensions, outside RF's full-rank assumption. See [baseline iterations](#baseline-iterations) for the stopping rules and counts.

### Figure 1

[Script](figure1.py) · [Figure](results/figure1.pdf) · [Individual panels](results/figure1_panels/) · [Trial records](results/figure1.json)

Each point is the **median of 20 paired trials** at ε = 0.10. We use seed 731148 with separate streams by panel, trial, rank and role.

Both methods have a cap of **20,000 iterations per fit**, including the [rank-50 extension](../supplement/accuracy.json). Only classical RANSAC in the middle panel reached it (100/100 fits). RANSAC+ uses C = 1.35 throughout.

**Columns** and **Candidates** give the samples per candidate and candidates per fit for classical RANSAC. The last four columns give the RANSAC+ settings and observed Stage 2 batch sizes B and draw counts T.

| Panel | d | RANSAC rank | Columns | Candidates | C′ | Min. B | B | T |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Left | 100 | True rank + 1 | 3–65 | 1–98 | 1.4 | 20 | 20–59 | 38–3,490 |
| Middle | 100 | 10 | 10 | 20,000 | 1.5 | 20 | 24 or 48 | 60 or 945 |
| Right | 10,000 | True rank | 2–50 | 1–184 | 1.39 | 16 | 16–59 | 24–3,490 |
| SM4 | 10,000 | 50 | 50–63 | 30–1,677 | 1.39 | 16 | 73 | 19,338 |

The **left panel** reports projector error and the **right panel** reports runtime at true ranks 2, 10, 20, 30 and 40. Both panels and the rank-50 extension use the noiseless [Table 1](#table-1) model and RANSAC stopping rule. One inlier eigenvalue remains 0.25 and all other nonzero inlier eigenvalues equal 1.

The **middle panel** reports projector error at σ² = 10⁻⁵, 10⁻⁴, 10⁻³, 10⁻² and 10⁻¹, pairing trials across levels. We fit the left singular vectors on the first 250 observations and project the other 250 onto the 50 trailing directions. The squared Gaussian-scaled median absolute deviation (MAD) of the pooled scores estimates the per-coordinate variance. RANSAC+ uses this estimate for the operator norm and multiplies it by d for the trace.

At each noise level, RANSAC+ accepted a first-stage batch of 32 and used 945 batches of size 48 in 19 trials. In the remaining trial it accepted 16 and used 60 batches of size 24. Classical RANSAC uses an angular tolerance of 0.1 radians and stops early only on unanimous agreement.

The **right panel** reports wall time with shading for the 25th–75th percentiles of each method. Fits run serially with one BLAS thread, alternating the method order. Timing includes budget selection and fitting. It excludes data generation, scoring, plotting and file operations. All fits enter the timing summary, including the two RANSAC+ rank errors at ranks 10 and 30.

The noiseless first-stage test accumulates squared residuals in blocks of 256 rows in the timing panel. The partial norm is a lower bound on the full norm, so the algorithm can reject a candidate once enough residuals are strictly positive to force a positive median. Near the numerical tolerance, it evaluates the full residual directly. We fixed the block size and sampling parameters after preliminary timing trials.

All timed fits finished within the 24-hour limit, including the 20 supplementary pairs at rank 50. Each rank-50 RANSAC+ fit accepted 64 columns in the first stage.

#### Batch sizes by rank

Each entry lists (batch size, draws) for RANSAC+. A multiplier after a pair gives the number of fits out of 20. The last row is the supplementary extension. For the accepted first-stage batch sizes 2, 4, 16, 32 and 64, the counts were 16, 4, 20, 23 and 37 on the left and 16, 4, 20, 28 and 32 on the right, excluding the extension.

| True rank | Left panel | Exact | Runtime protocol | Exact |
|---:|---|---:|---|---:|
| 2 | (20, 38) | 20/20 | (16, 24) | 20/20 |
| 10 | (20, 38) | 20/20 | (16, 24) × 11, (17, 27) × 9 | 19/20 |
| 20 | (30, 118) × 2, (31, 133) × 18 | 20/20 | (30, 118) × 2, (31, 133) × 18 | 20/20 |
| 30 | (44, 592) × 1, (45, 665) × 19 | 20/20 | (42, 470) × 1, (44, 592) × 2, (45, 665) × 17 | 19/20 |
| 40 | (59, 3490) | 20/20 | (59, 3490) | 20/20 |
| 50 | — | — | (73, 19338) | 20/20 |

### Figure 2

[Script](figure2.py) · [Figure](results/figure2.pdf) · [Trial records](results/figure2.json)

Figure 2 runs Algorithm 4.1 alone with seed 2025, C = 2 and the known noise trace σ². Each cell shows the **mean ratio of coarse rank to true rank over 20 trials**. The true rank is 10. Corruption ranges from 0% to 45% in steps of 5%, plus 49%. The six noise levels are zero and the five nonzero levels in Figure 1.

Within each trial, all 66 cells share the underlying observations, replacement order, noise draws and estimator draws. The JSON records the accepted batch size separately from the returned rank. The saved cell means range from 1.00 to 2.64. None of the 1,320 fits returned a rank below 10.

We imposed no iteration cap. In 960 fits, Algorithm 4.1 stopped after four batches (2, 4, 8, 16 columns). The remaining 360 fits required a fifth batch of 32 columns.

At ε = 0.2 and σ² = 0.01, 15 trials returned rank 16 and five returned rank 32. Their mean rank ratio is 2.00. The [paired comparison with SM1](#comparing-figure-2-and-sm1) separates the influence of the noise estimate from the difference between means and medians.

## Table 2 and Figure 3

[Script](section5.py) · [LaTeX table](results/table2.tex) · [Figure](results/figure3.pdf) · [Scores and timings](results/table2.json) · [Frame counts](results/table2_counts.npz)

### Data and fitting

We use frames 1–3,600 of the [CDnet snowFall sequence](https://changedetection.vitalab.usherbrooke.ca/static/dataset/badWeather/snowFall.zip) at native resolution (720 × 480), in grayscale without centering. STE, FMS, GGD and RANSAC+ use the full frame span with intensities divided by 255. RPCA operates in the original pixel units. All four competitors receive rank five. Fit seeds are 2026–2030 in Table 2 order.

For **RANSAC+**, we estimate a diagonal noise covariance by squaring the Gaussian-scaled temporal MAD at each pixel on 200 frames sampled with seed 2025. The sum and maximum of the diagonal entries give the trace (74.16575) and operator norm (0.0163611) without a sample-edge multiplier.

With C = 1.15, C′ = 5 and ε = 0.4, the first stage tried batches of size 2 and 4 and returned coarse rank 4. The second stage returned rank 1 after 130,488 batches of size 20, below the cap of 1,000,000. Here ε controls the budget. This video application falls outside the column-contamination and Gaussian-noise model. See [baseline iterations](#baseline-iterations) for the other four methods.

### Detection and evaluation

All methods threshold absolute reconstruction residuals at six times the Gaussian-scaled framewise MAD and apply a 7 × 7 square opening. We selected the RANSAC+ parameters first and then the common detector by pooled RANSAC+ F-measure on frames 800, 810, …, 2,190. These 140 calibration frames include frame 900 in Figure 3 and contribute to the reported scores.

We evaluate **all 2,801 annotated frames** from 800 through 3,600, including 870 with foreground and 1,931 with background only. We pool pixel counts inside the spatial region of interest using label 255 for foreground and 0 for background. We ignore labels 50, 85 and 170. The NPZ file records frame IDs, method order, count order and pixel counts.

Table 2 reports one fit time per method on ARM64 with OpenBLAS 0.3.31 and a two-thread limit. It includes mapping the fitted basis back to pixels where needed and rescaling the Gram matrix for RPCA. It excludes frame loading, common preprocessing, noise estimation, calibration, mask generation and scoring. The common coordinates come from the Cholesky factor of the frame Gram matrix without rank truncation. We compute residuals for every method on the same [0, 1] intensity scale.

## Baseline iterations

[Table 1 records](results/table1.json) · [Table 2 records](results/table2.json) · [Implementations](../src/competitors.py)

STE, FMS, GGD and RPCA use all columns per update (500 in Table 1 and 3,600 in Table 2). RF samples 100 columns. For RPCA, iterations and caps apply to each rank separately. We count a fit once if any rank reached its cap.

| Method | Table 1 iterations | Cap | At cap | Table 2 iterations | Cap | At cap |
|---|---:|---:|---:|---:|---:|---:|
| STE | 1–9 | 200 | 0/180 | 5 | 100 | 0/1 |
| FMS | 1–200 | 200 | 78/180 | 17 | 100 | 0/1 |
| GGD | 1–580 | 1,000 | 0/180 | 142 | 1,000 | 0/1 |
| RPCA | 27–45 | 45 | 35/180 | 15, 15, 16, 14, 16 | 20 | 0/1 |
| RF | 1 | 1,000 | 0/180 | — | — | — |

The stopping tolerances are 10⁻⁸ for Table 1 and 10⁻⁴ for Table 2. STE uses γ = 10⁻³. FMS uses p = 1 with divisor floor 10⁻¹⁰. GGD starts at step size 1/d and halves it every 20 iterations. RPCA uses stagewise AltProj with β = 1/√max(d, n). RF uses the supplied rank.

## Supplementary material

### Figures SM1 and SM2

[Script](supplement_sensitivity.py) · [SM1](../supplement/Pictures_folder/ransac+_2d_sensitivity_fs_rank_.png) · [SM2](../supplement/Pictures_folder/ransac+_2d_sensitivity_error_.png) · [Trial records](../supplement/sensitivity.json)

The sensitivity study uses **21 paired trials per cell**, seed 20261210 and stream 4. The model has n = 500, d = 100, true rank 10, outlier rank 2, ε = 0.2 and σ² = 0.01. All nonzero inlier eigenvalues equal 1 and both nonzero outlier eigenvalues equal 10.

| Parameter | Values |
|---|---|
| First-stage constant C | 2, 2.5, 3, 4, 5, 6 |
| Second-stage multiplier C′ | 1, 1.125, 1.25, 1.5, 5/3, 1.875 |

Projected MAD removes the 50 leading left singular directions. For each residual row, subtract its median and multiply the median absolute deviation by 1.4826. Sum the squared scales and divide by d − 50 to obtain the variance estimate. Multiply that estimate by d for the trace and by (1 + √(d/n))² for the operator input. Only the sensitivity study uses this latter multiplier.

SM1 and SM2 share the same 756 fits with a cap of 20,000 draws. SM1 shows the median coarse rank and the number of correct final ranks. SM2 reports the median projector error and its quartiles across all 21 trials in each cell, including rank errors.

| Coarse rank | Quantity | C′ = 1 | 1.125 | 1.25 | 1.5 | 5/3 | 1.875 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | Batch size | 16 | 18 | 20 | 24 | 27 | 30 |
| 16 | Draws | 172 | 275 | 439 | 1,123 | 2,285 | 4,669 |
| 32 | Batch size | 32 | 36 | 40 | 48 | 54 | 60 |
| 32 | Draws | 7,540 | 19,793 | 20,000 | 20,000 | 20,000 | 20,000 |

For each C′, the coarse rank was 16 in 100 fits and 32 in 26 fits with MAD. With the [true noise inputs](#table-sm1), these counts were 115 and 11. At C′ = 1.875, the probability of sampling at least one all-inlier batch was 99.00% for a batch of 30 and 1.15% for a batch of 60.

#### Comparing Figure 2 and SM1

The following rows all use C = 2, ε = 0.2, σ² = 0.01 and true rank 10. Figure 2 uses the Table 1 spectrum. The last two rows use the **same 21 sensitivity datasets and seeds**. Each dataset contributes once because C′ only enters the second stage. To reproduce the last row, use the `known` fits in the `sensitivity` section of [noise.json](../supplement/noise.json).

| Data and noise input | Rank 16 | Rank 32 | Median coarse rank | Mean rank ratio |
|---|---:|---:|---:|---:|
| Figure 2, known trace | 15 | 5 | 16 | 2.00 |
| SM1, projected MAD | 5 | 16 | 32 | 2.82 |
| SM1, known trace | 17 | 4 | 16 | 1.90 |

### Additional checks

- [Accuracy and caps](supplement_accuracy.py) extends the Figure 1 runtime protocol to rank 50 with 20 paired trials, keeping δ = 0.01 and the 20,000-hypothesis cap. RANSAC+ used 19,338 batches of size 73 in each fit. The script also replays the 60 Table 1 sampling sequences at 30%, 35% and 40% corruption under Table 1's own cap. Synthetic labels count replacements only after sampling. See the [accuracy records](../supplement/accuracy.json).
- [Noise inputs](supplement_noise.py) pairs all 100 noisy Figure 1 fits and all 756 sensitivity fits with runs using the known noise inputs. Each comparison reuses the observations, fit seeds, δ = 0.01 and the 20,000-draw cap. The batch size and draw count are recomputed when the coarse rank changes. See the [noise records](../supplement/noise.json).

### Table SM1

Both rows use the [same grid and sampling rule](#figures-sm1-and-sm2) on the same 21 data sets. With either noise input, a fit reached the 20,000-draw cap exactly when the coarse rank was 32 and C′ ≥ 1.25. The median includes all 756 fits, including rank errors.

| Noise inputs for SM1 and SM2 | At cap | Correct rank | Median projector error |
|---|---:|---:|---:|
| Projected MAD as used in SM1 and SM2 | 104/756 | 666/756 | 0.1264 |
| True trace and operator norm | 44/756 | 712/756 | 0.1297 |

RANSAC+ recovered the true rank in 88.1% of the runs with MAD and 94.2% with known noise parameters. The median subspace recovery errors were similar, at 0.1264 and 0.1297, respectively.
