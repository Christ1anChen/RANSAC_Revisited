# Experimental settings

[arXiv:2504.09648](https://arxiv.org/abs/2504.09648) · [Reproduction commands](../README.md#reproduction) · [Saved results](../README.md#results) · [Supplementary source](../supplement/ex_supplement.tex)

[Table 1](#table-1) · [Figure 1](#figure-1) · [Figure 2](#figure-2) · [Table 2 and Figure 3](#table-2-and-figure-3) · [Baseline iterations](#baseline-iterations) · [Supplementary material](#supplementary-material)

Run `python test/report.py` from the repository root to recompute the comparisons below from the saved trials. The [script](report.py) uses the same trial IDs and fit seeds to pair the estimated and known noise inputs. It reads the original pixel counts for Table 2.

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

The default sampling rule follows (4.4)–(4.5). In the reported experiments we choose the number of iterations using the probability of drawing an all-inlier batch of size B. Given n observations and an assumed corruption fraction ε, the target draw count T is the smallest positive integer satisfying

```math
m = \lfloor n\epsilon \rfloor, \qquad
p_B = \frac{\binom{n-m}{B}}{\binom{n}{B}}, \qquad
(1-p_B)^T \leq \delta.
```

Here δ controls the chance of missing all clean batches before capping, provided a clean batch is possible. A clean draw alone does not guarantee recovery. The practical values of C, C′ and n were chosen empirically. Even when (4.4)–(4.5) yield a feasible budget, the other assumptions of the theorems still need to hold for the bounds to apply.

We include every capped fit. In the two-stage trial records, `coarse_batches` lists the first-stage sample sizes and `coarse_rank` gives the dimension of the accepted span. The second-stage draw count is `plus_trials` in Table 1, `hypotheses` in Figure 1 and Table 2, and `draws` in the sensitivity study. The flag `cap_reached` means the iteration count equaled the cap. The sensitivity study also records `cap_binding`, which means the uncapped target exceeded the cap.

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

RANSAC+ uses zero noise inputs, C = 1 and δ = 0.01. The second-stage batch size is

```math
B = \max\left(26,\ \min\left(
  \left\lceil \frac{\hat{r}}{1-2\epsilon} \right\rceil,
  \left\lceil 2.55\hat{r} \right\rceil
\right)\right).
```

| Corruption | RANSAC+ batch size | Draws per fit | Exact recoveries |
|---:|---:|---:|---:|
| 0% | 26 | 1 | 20/20 |
| 5% | 26 | 16 | 20/20 |
| 10% | 26 | 75 | 20/20 |
| 15% | 26 | 353 | 20/20 |
| 20% | 26 | 1,802 | 20/20 |
| 25% | 26 | 10,223 | 20/20 |
| 30% | 30 | 200,000 | 17/20 |
| 35% | 31 | 200,000 | 2/20 |
| 40% | 31 | 200,000 | 0/20 |

Both RANSAC methods have a cap of 200,000 hypotheses. RANSAC+ reached it in every fit at 30%, 35% and 40%. Classical RANSAC never reached it. It receives the true rank, uses an angular tolerance of 10⁻⁷ radians and stops at a strict majority.

Stage 1 accepted 16 columns in 157 of the 180 fits and 32 in the remaining 23. In the 60 capped fits the sampled columns spanned the joint 12-dimensional space. The [cap diagnostic](supplement_accuracy.py) replays the original draws and uses the replacement labels only after fitting. The [diagnostic records](../supplement/accuracy.json) give the number of clean draws and the smallest inlier count in each run.

At 40% corruption, only two trials included an all-inlier batch. These same trials also contained batches with just seven and six inliers, respectively. Since the outliers span at most two dimensions, those batches had rank at most nine and eight. In the noiseless case, Stage 2 selects a batch of minimum rank, so it passed over the rank-ten all-inlier batch in both trials. The cap alone therefore cannot explain the failures.

The other methods also receive rank ten. The data span at most 12 dimensions, outside RF's full-rank assumption. See [baseline iterations](#baseline-iterations) for the stopping rules and counts.

### Figure 1

[Script](figure1.py) · [Figure](results/figure1.pdf) · [Individual panels](results/figure1_panels/) · [Trial records](results/figure1.json)

Each point is the **median of 20 paired trials** at ε = 0.10. We use seed 731148 with separate streams by panel, trial, rank and role.

**All three panels use a cap of 20,000 hypotheses per method per fit.** RANSAC+ uses C = 1.35 and δ = 0.01 throughout, targeting a 99% chance of drawing at least one all-inlier batch before capping. Its second-stage batch size is the larger of the panel minimum and the coarse rank multiplied by C′ and rounded up.

| Panel | d | Rank given to RANSAC | Minimum batch | C′ | RANSAC hypotheses used | RANSAC+ batches used |
|---|---:|---|---:|---:|---:|---:|
| Left | 100 | True rank + 1 | 20 | 1.4 | 1–98 | 38–3,490 |
| Middle | 100 | 10 | 20 | 1.5 | 20,000 | 60 or 945 |
| Right | 10,000 | True rank | 16 | 1.39 | 1–184 | 24–3,490 |

The left and right panels are noiseless. They vary the true rank over 2, 10, 20, 30 and 40. One inlier eigenvalue remains 0.25 and all other nonzero inlier eigenvalues equal 1.

The **left panel** reports projector error when classical RANSAC receives a rank one above the true value.

The **middle panel** reports projector error at σ² = 10⁻⁵, 10⁻⁴, 10⁻³, 10⁻² and 10⁻¹, pairing trials across levels. We fit the left singular vectors on the first 250 observations and project the other 250 onto the 50 trailing directions. The squared Gaussian-scaled median absolute deviation (MAD) of the pooled scores estimates the per-coordinate variance. RANSAC+ uses this estimate for the operator norm and multiplies it by d for the trace.

At each noise level, RANSAC+ accepted a first-stage batch of 32 and used 945 batches of size 48 in 19 trials. In the remaining trial it accepted 16 and used 60 batches of size 24. Classical RANSAC uses an angular tolerance of 0.1 radians and stops early only on unanimous agreement in the noisy panel. All 100 noisy classical RANSAC fits reached the cap. No other Figure 1 fit reached it.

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

Classical RANSAC samples successive columns in random order until they span the requested dimension. A hypothesis used 10–28 columns in Table 1, 3–65 on the left of Figure 1, exactly 10 in the middle, 2–50 on the right and 50–63 in the rank-50 check. The per-fit frequency counts are in `sample_size_counts`.

### Figure 2

[Script](figure2.py) · [Figure](results/figure2.pdf) · [Trial records](results/figure2.json)

Figure 2 runs Algorithm 4.1 alone with seed 2025, C = 2 and the known noise trace σ². Each cell shows the **mean ratio of coarse rank to true rank over 20 trials**. The true rank is 10. Corruption ranges from 0% to 45% in steps of 5%, plus 49%. The six noise levels are zero and the five nonzero levels in Figure 1.

Within each trial, all 66 cells share the underlying observations, replacement order, noise draws and estimator draws. The JSON records the accepted batch size separately from the returned rank. The saved cell means range from 1.00 to 2.64. None of the 1,320 fits returned a rank below 10.

The accepted batch size was 16 in 960 fits and 32 in 360 fits. At ε = 0.2 and σ² = 0.01, 15 trials returned rank 16 and five returned rank 32. Their mean rank ratio is 2.00. The [paired comparison with SM1](#comparing-figure-2-and-sm1) separates the influence of the noise estimate from the difference between means and medians.

## Table 2 and Figure 3

[Script](section5.py) · [LaTeX table](results/table2.tex) · [Figure](results/figure3.pdf) · [Scores and timings](results/table2.json) · [Frame counts](results/table2_counts.npz)

### Data and fitting

We use frames 1–3,600 of the [CDnet snowFall sequence](https://changedetection.vitalab.usherbrooke.ca/static/dataset/badWeather/snowFall.zip) at native resolution (720 × 480), in grayscale without centering. STE, FMS, GGD and RANSAC+ use the full frame span with intensities divided by 255. RPCA operates in the original pixel units. All four competitors receive rank five. Fit seeds are 2026–2030 in Table 2 order.

For **RANSAC+**, we estimate a diagonal noise covariance by squaring the Gaussian-scaled temporal MAD at each pixel on 200 frames sampled with seed 2025. The sum and maximum of the diagonal entries give the trace (74.16575) and operator norm (0.0163611) without a sample-edge multiplier.

With C = 1.15, C′ = 5, ε = 0.4 and δ = 0.01, the first stage tried batches of size 2 and 4 and returned coarse rank 4. The second stage returned rank 1 after 130,488 batches of size 20, below the cap of 1,000,000. Here ε controls the budget. This video application falls outside the column-contamination and Gaussian-noise model.

### Detection and evaluation

All methods threshold absolute reconstruction residuals at six times the Gaussian-scaled framewise MAD and apply a 7 × 7 square opening. We selected the RANSAC+ parameters first and then the common detector by pooled RANSAC+ F-measure on frames 800, 810, …, 2,190. These 140 calibration frames include frame 900 in Figure 3 and contribute to the reported scores.

We evaluate **all 2,801 annotated frames** from 800 through 3,600, including 870 with foreground and 1,931 with background only. We pool pixel counts inside the spatial region of interest using label 255 for foreground and 0 for background. We ignore labels 50, 85 and 170. The NPZ file records frame IDs, method order, count order and pixel counts.

Table 2 reports one fit time per method on ARM64 with OpenBLAS 0.3.31 and a two-thread limit. It includes mapping the fitted basis back to pixels where needed and rescaling the Gram matrix for RPCA. It excludes frame loading, common preprocessing, noise estimation, calibration, mask generation and scoring. The common coordinates come from the Cholesky factor of the frame Gram matrix without rank truncation. We compute residuals for every method on the same [0, 1] intensity scale.

## Baseline iterations

[Table 1 records](results/table1.json) · [Table 2 records](results/table2.json) · [Implementations](../src/competitors.py)

Each Table 1 method has 180 fits. Table 2 has one fit per method. For RPCA, the limits and iteration counts are per rank stage. A fit counts as capped if any stage reached its limit.

| Method | Table 1 iterations | Limit | Capped fits | Table 2 iterations | Limit | Capped fits |
|---|---:|---:|---:|---:|---:|---:|
| STE | 1–9 | 200 | 0 | 5 | 100 | 0 |
| FMS | 1–200 | 200 | 78 | 17 | 100 | 0 |
| GGD | 1–580 | 1,000 | 0 | 142 | 1,000 | 0 |
| RPCA | 27–45 | 45 | 35 | 15, 15, 16, 14, 16 | 20 | 0 |
| RF | 1 | 1,000 | 0 | — | — | — |

STE, FMS, GGD and RPCA use all observations per update. Their tolerances are 10⁻⁸ for Table 1 and 10⁻⁴ for Table 2. STE uses γ = 10⁻³. FMS uses p = 1 with divisor floor 10⁻¹⁰. GGD starts at step size 1/d and halves it every 20 iterations. RPCA uses stagewise AltProj with β = 1/√max(d, n). RF uses fixed rank, tolerance 10⁻⁸ and samples of 100 columns.

## Supplementary material

### Figures SM1 and SM2

[Script](supplement_sensitivity.py) · [SM1](../supplement/Pictures_folder/ransac+_2d_sensitivity_fs_rank_.png) · [SM2](../supplement/Pictures_folder/ransac+_2d_sensitivity_error_.png) · [Trial records](../supplement/sensitivity.json)

The sensitivity study uses **21 paired trials per cell**, seed 20261210 and stream 4. The model has n = 500, d = 100, true rank 10, outlier rank 2, ε = 0.2 and σ² = 0.01. All nonzero inlier eigenvalues equal 1 and both nonzero outlier eigenvalues equal 10.

| Parameter | Values |
|---|---|
| First-stage constant C | 2, 2.5, 3, 4, 5, 6 |
| Second-stage multiplier C′ | 1, 1.125, 1.25, 1.5, 5/3, 1.875 |

Projected MAD removes the 50 leading left singular directions. For each residual row, subtract its median and multiply the median absolute deviation by 1.4826. Sum the squared scales and divide by d − 50 to obtain the variance estimate. Multiply that estimate by d for the trace and by (1 + √(d/n))² for the operator input. Only the sensitivity study uses this latter multiplier.

The second-stage batch size equals C′ times the coarse rank, rounded up. As in Figure 1, we use δ = 0.01 and a cap of 20,000 draws. SM1 shows the median coarse rank and the number of correct final ranks. SM2 reports the median projector error and its quartiles across all 21 trials in each cell, including rank errors.

| Coarse rank | Quantity | C′ = 1 | 1.125 | 1.25 | 1.5 | 5/3 | 1.875 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | Batch size | 16 | 18 | 20 | 24 | 27 | 30 |
| 16 | Draws | 172 | 275 | 439 | 1,123 | 2,285 | 4,669 |
| 32 | Batch size | 32 | 36 | 40 | 48 | 54 | 60 |
| 32 | Draws | 7,540 | 19,793 | 20,000 | 20,000 | 20,000 | 20,000 |

Each column covers 100 fits with coarse rank 16 and 26 fits with coarse rank 32. The cap shortened 104 of 756 fits, all with coarse rank 32 and C′ ≥ 1.25. At C′ = 1.875, the probability of sampling at least one all-inlier batch was 99.00% for a batch of 30 and 1.15% for a batch of 60. Across the grid, RANSAC+ recovered rank 10 in 666 of 756 fits. The 36 settings within a trial share the same data.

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

Each row combines all 36 choices of (C, C′) on the same 21 data sets. The first fraction counts fits that reached 20,000 iterations. The second counts fits that returned rank 10. The median includes all 756 fits, including rank errors.

| Noise inputs for SM1 and SM2 | Reached cap | Correct rank | Median projector error |
|---|---:|---:|---:|
| Projected MAD as used in SM1 and SM2 | 104/756 | 666/756 | 0.1264 |
| True trace and operator norm | 44/756 | 712/756 | 0.1297 |

RANSAC+ recovered the true rank in 88.1% of the runs with MAD and 94.2% with known noise parameters. The median subspace recovery errors were similar, at 0.1264 and 0.1297, respectively.
