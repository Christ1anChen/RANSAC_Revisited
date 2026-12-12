# Experimental settings

[arXiv:2504.09648](https://arxiv.org/abs/2504.09648) · [Reproduction commands](../README.md#reproduction) · [Saved results](../README.md#results) · [Supplementary source](../supplement/ex_supplement.tex)

[Table 1](#table-1) · [Figure 1](#figure-1) · [Figure 2](#figure-2) · [Table 2 and Figure 3](#table-2-and-figure-3) · [Supplementary material](#supplementary-material)

## Estimator and reporting conventions

[Algorithm 4.1](../src/ransac_plus.py) starts with two columns and doubles the batch size until the median residual on the remaining observations is at most the threshold below. It returns a basis for the accepted span. Its dimension can be smaller than the batch size when the sampled columns are linearly dependent.

```math
\eta_1 = C\sqrt{\mathrm{tr}(\Sigma_\xi)}, \qquad \hat{r} = \mathrm{rank}(X_B).
```

Algorithm 4.2 samples columns uniformly without replacement within each batch. Batches are independent. It applies the threshold in (4.6) to the singular values of the projected batch matrix divided by the square root of the batch size. It selects the smallest admissible rank and keeps the first batch minimizing the next singular value. All two-stage experiments use this rule.

The [supplementary reference experiment](#supplementary-material) uses the uncapped sampling rule in (4.4)–(4.5). The practical experiments use the probability of drawing an all-inlier batch of size B. Given n observations and an assumed corruption fraction ε, the target draw count T is the smallest positive integer satisfying

```math
m = \lfloor n\epsilon \rfloor, \qquad
p_B = \frac{\binom{n-m}{B}}{\binom{n}{B}}, \qquad
(1-p_B)^T \leq \delta.
```

Before capping, the probability of drawing no all-inlier batch is at most δ under this sampling model. A clean draw alone does not guarantee recovery. We include every capped fit in the results. The JSON records distinguish first-stage batch sizes, coarse ranks, second-stage budgets and cap indicators.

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

The other methods also receive rank ten. STE and FMS use at most 200 iterations, GGD uses 1,000 and RPCA uses 45 per rank. Their stopping tolerance is 10⁻⁸. RF uses the fixed-rank implementation, tolerance 10⁻⁸ and at most 1,000 samples of 100 columns. The data span at most 12 dimensions, outside RF's full-rank assumption. The trial records list the parameters and actual iteration counts.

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

At each noise level, RANSAC+ used 945 batches of size 48 in 19 trials and 60 batches of size 24 in one trial. Classical RANSAC uses an angular tolerance of 0.1 radians and stops early only on unanimous agreement in the noisy panel. All 100 noisy classical RANSAC fits reached the cap. No other Figure 1 fit reached it.

The **right panel** reports wall time with shading for the 25th–75th percentiles of each method. Fits run serially with one BLAS thread, alternating the method order. Timing includes budget selection and fitting. It excludes data generation, scoring, plotting and file operations. The first-stage median test accumulates noiseless residuals in blocks of 256 rows. All fits enter the timing summary, including the two RANSAC+ rank errors at ranks 10 and 30.

### Figure 2

[Script](figure2.py) · [Figure](results/figure2.pdf) · [Trial records](results/figure2.json)

Figure 2 runs Algorithm 4.1 alone with seed 2025, C = 2 and the known noise trace σ². Each cell shows the **mean ratio of coarse rank to true rank over 20 trials**. The true rank is 10. Corruption ranges from 0% to 45% in steps of 5%, plus 49%. The six noise levels are zero and the five nonzero levels in Figure 1.

Within each trial, all 66 cells share the underlying observations, replacement order, noise draws and estimator draws. The JSON records the accepted batch size separately from the returned rank. The saved cell means range from 1.00 to 2.64. None of the 1,320 fits returned a rank below 10.

## Table 2 and Figure 3

[Script](section5.py) · [LaTeX table](results/table2.tex) · [Figure](results/figure3.pdf) · [Scores and timings](results/table2.json) · [Frame counts](results/table2_counts.npz)

### Data and fitting

We use frames 1–3,600 of the [CDnet snowFall sequence](https://changedetection.vitalab.usherbrooke.ca/static/dataset/badWeather/snowFall.zip) at native resolution (720 × 480), in grayscale without centering. STE, FMS, GGD and RANSAC+ use the full frame span with intensities divided by 255. RPCA operates in the original pixel units. All four competitors receive rank five. Fit seeds are 2026–2030 in Table 2 order.

For **RANSAC+**, we estimate a diagonal noise covariance by temporal pixelwise MAD on 200 frames sampled with seed 2025. With C = 1.15, C′ = 5, ε = 0.4 and δ = 0.01, the fit returned coarse rank 4 and final rank 1. It used 130,488 batches of size 20, below the cap of 1,000,000. Here ε controls the budget. This video application falls outside the column-contamination and Gaussian-noise model.

### Detection and evaluation

All methods threshold absolute reconstruction residuals at six times the Gaussian-scaled framewise MAD and apply a 7 × 7 square opening. We selected the RANSAC+ parameters first and then the common detector by pooled RANSAC+ F-measure on frames 800, 810, …, 2,190. These 140 calibration frames include frame 900 in Figure 3 and contribute to the reported scores.

We evaluate **all 2,801 annotated frames** from 800 through 3,600, including 870 with foreground and 1,931 with background only. We pool pixel counts inside the spatial region of interest using label 255 for foreground and 0 for background. We ignore labels 50, 85 and 170. The NPZ file records frame IDs, method order, count order and pixel counts.

Table 2 reports one fit time per method. It excludes frame loading, common preprocessing, noise estimation, calibration, mask generation and scoring.

## Supplementary material

### Figures SM1 and SM2

[Script](supplement_sensitivity.py) · [SM1](../supplement/Pictures_folder/ransac+_2d_sensitivity_fs_rank_.png) · [SM2](../supplement/Pictures_folder/ransac+_2d_sensitivity_error_.png) · [Trial records](../supplement/sensitivity.json)

The sensitivity study uses **21 paired trials per cell**, seed 20261210 and stream 4. The model has n = 500, d = 100, true rank 10, outlier rank 2, ε = 0.2 and σ² = 0.01. All nonzero inlier eigenvalues equal 1 and both nonzero outlier eigenvalues equal 10.

| Parameter | Values |
|---|---|
| First-stage constant C | 2, 2.5, 3, 4, 5, 6 |
| Second-stage multiplier C′ | 1, 1.125, 1.25, 1.5, 5/3, 1.875 |

Projected MAD removes the 50 leading directions and uses the factor (1 + √(d/n))² for the operator norm estimate. The second-stage batch size equals C′ times the coarse rank, rounded up. With δ = 0.01, 356 of 756 fits reached the 2,000-draw cap. SM1 shows the median coarse rank and the number of correct final ranks. SM2 reports the median projector error and its quartiles across all trials.

The uncapped reference uses stream 1, n = 2,000, ε = 0.01, C = K = 1, δ = 0.1, 0.01 or 0.001, and the known noise trace and operator norm.

### Additional checks

- [Accuracy and caps](supplement_accuracy.py) extends the Figure 1 runtime protocol to rank 50 with 20 paired trials, keeping δ = 0.01 and the 20,000-hypothesis cap. RANSAC+ used 19,338 batches of size 73 in each fit. The script also replays the 60 Table 1 sampling sequences at 30%, 35% and 40% corruption under Table 1's own cap. Synthetic labels count replacements only after sampling. See the [accuracy records](../supplement/accuracy.json).
- [Noise inputs](supplement_noise.py) pairs all 100 noisy Figure 1 fits and all 756 sensitivity fits with runs using the known noise inputs. It also isolates the effect of the operator multiplier for SM1 and SM2. The paired runs reuse observations and fit seeds. See the [noise records](../supplement/noise.json).
