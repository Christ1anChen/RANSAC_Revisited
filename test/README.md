# Experimental settings

[Paper on arXiv](https://arxiv.org/abs/2504.09648) · [Reproduce the experiments](../README.md#reproduction) · [Saved results](../README.md#results) · [Supplementary material](../supplement/ex_supplement.tex)

[Table 1](#table-1) · [Figure 1](#figure-1) · [Figure 2](#figure-2) · [Table 2 and Figure 3](#table-2-and-figure-3) · [Other methods](#baseline-iterations) · [Figures SM1 and SM2](#figures-sm1-and-sm2) · [Table SM1](#table-sm1) · [Section SM4](#additional-checks)

Run `python test/report.py` from the repository root to [recompute the main comparisons](report.py) from the saved trials.

## Methods and evaluation

We compare the methods on the same data in each trial. **At cap** gives the fraction of runs that reached the iteration limit. We include these runs in the results.

### RANSAC+

In [Stage 1](../src/ransac_plus.py), we start with two random columns and measure the distance from each remaining observation to their span. If the median distance exceeds η₁, we double the batch size and try again.

```math
\eta_1 = C\sqrt{\mathrm{tr}(\Sigma_\xi)}, \qquad \hat r = \mathrm{rank}(X_B).
```

The **coarse rank** is the rank of the accepted batch. In Table 1, for example, 16 columns can span the ten inlier directions and both outlier directions, giving a coarse rank of 12.

In Stage 2, we project the data onto this subspace. Each iteration draws an independent batch of B columns, sampled uniformly without replacement. We divide the singular values by √B and count how many exceed the noise threshold η₂ in (4.6). The smallest count across batches gives the **final rank**, with a minimum of one.

<details>
<summary>Singular values and batch selection in Algorithm 4.2</summary>

For batch j, the squared normalized singular values are the eigenvalues of the sample covariance matrix.

```math
\hat{\sigma}_k^{(j)} = \frac{\sigma_k(\widehat X_j)}{\sqrt B}, \qquad
\bigl(\hat{\sigma}_k^{(j)}\bigr)^2 = \gamma_k\!\left(\frac{1}{B}\widehat X_j\widehat X_j^\top\right).
```

For final rank k, we use the batch with the smallest normalized singular value at position k + 1. We keep the first batch in a tie.

</details>

#### Batch size and iteration count

By default, RANSAC+ follows (4.4)–(4.5). The experiments use the [sampling rule](experiment_utils.py) in Section SM1. For n observations with m outliers, B is the Stage 2 batch size and p<sub>B</sub> is the probability that a batch contains only inliers.

```math
B = \max\{B_{\min},\lceil C'\hat r\rceil\}, \qquad
m = \lfloor n\epsilon \rfloor, \qquad
p_B = \frac{\binom{n-m}{B}}{\binom{n}{B}}.
```

We set δ = 0.01 and choose the smallest T for which (1 − p<sub>B</sub>)<sup>T</sup> ≤ δ. This gives at least a 99% chance of drawing a batch of inliers unless the cap cuts the run short. The minimum batch size is 1 unless otherwise specified.

Drawing a batch of inliers does not guarantee recovery, as [Table 1](#table-1) illustrates. We chose C, C′ and n empirically. Some settings fall outside the assumptions of Theorems 4.1 and 4.6.

### Classical RANSAC

In each iteration, [classical RANSAC](../src/competitors.py) samples columns without replacement until they span a subspace of the specified rank. It checks all n observations and keeps the subspace with the most inliers.

A point counts as an inlier if its distance to the subspace is at most sin(θ) times its distance from the origin, allowing for rounding error.

- **Noiseless data.** With θ = 10⁻⁷ radians, a point must lie almost exactly in the subspace. RANSAC stops once more than half the observations count as inliers.
- **Figure 1 (middle).** With θ = 0.1 radians, the allowed distance is about 10% of the point's distance from the origin. RANSAC stops early only if all observations count as inliers.

### Subspace recovery error

The [subspace error](synthetic.py) is the spectral norm of the difference between the estimated and true orthogonal projection matrices. It is zero for identical subspaces and one whenever their ranks differ.

In noiseless experiments, we count recovery as exact if the error is below 10⁻⁷. Table 1 uses 10⁻¹⁰ for boldface. Rank recovery requires only that the final rank equal the true rank.

<details>
<summary>Batch sizes and iteration counts in the saved results</summary>

For RANSAC+, `coarse_batches` lists the batch sizes tried in Stage 1 and `coarse_rank` gives the rank it returned. See the Stage 2 batch size and iteration count in the records for [Table 1](results/table1.json#L167-L169), [Figure 1](results/figure1.json#L117-L120), [Table 2](results/table2.json#L345-L347) and [Figures SM1 and SM2](../supplement/sensitivity.json#L91-L93).

For classical RANSAC, `sample_size_counts` records how many candidates used each sample size. The flag `cap_reached` means the iteration count equaled the cap. In the sensitivity study, `cap_binding` means the requested count exceeded the cap.

</details>

## Main synthetic model

Table 1 and Figures 1–2 share the following model, with the changes for each panel described under [Figure 1](#figure-1).

| Parameter | Value |
|---|---|
| Sample size and ambient dimension | n = 500, d = 100 |
| Inlier covariance | Rank 10 with nine eigenvalues of 1 and one of 0.25 |
| Outlier covariance | Rank 2 with both nonzero eigenvalues equal to 5 |
| Gaussian noise | Variance σ²/d in each coordinate, with σ² = 0 in noiseless experiments |

We [generate](synthetic.py) independent, zero-mean Gaussian inliers and outliers on two orthogonal subspaces. We replace a fraction ε of the inliers at random, then add independent Gaussian noise to all observations.

In preliminary trials, we chose the eigenvalues to make recovery difficult for STE, FMS, GGD and RandomizedFind (RF). We also checked the rank and subspace error of RANSAC+ under Gaussian noise.

### Table 1

[Script](table1.py) · [LaTeX table](results/table1.tex) · [Trial records](results/table1.json)

We vary the fraction of outliers from 0% to 40% without adding noise. Table 1 reports the **median subspace error over 20 independent trials**. We supply the true rank of 10 to all competing methods. RANSAC+ estimates it from the data.

Within each trial, we reuse the same inliers, outliers and replacement order across corruption levels (seed 731147, stream 4). Each method has its own random seed.

Both RANSAC methods have a cap of 200,000 iterations. Classical RANSAC used 10–28 columns per candidate and finished in 1–513 iterations. RANSAC+ uses C = 1, C′ = min{1/(1 − 2ε), 2.55} and a minimum batch size of 26.

The last five columns describe RANSAC+. For example, `16 (19)` means that Stage 1 accepted 16 columns in 19 runs.

| Outliers | RANSAC iterations | Stage 1 size (runs) | Stage 2 size B | Iterations T | At cap | Exact recoveries |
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

In each of the 60 runs that reached the cap, Stage 1 preserved all ten inlier directions. At 40% corruption, Stage 2 drew a batch containing only inliers in just two trials. In those trials it also drew batches with only seven and six inliers, respectively.

The outliers span only two dimensions, so these batches had rank below 10. With no noise, Stage 2 selects a batch of minimum rank. This explains why recovery failed even in these two trials. See the [Section SM4 results](../supplement/accuracy.json) for the counts.

The data matrix has rank at most 12, so RF's full-rank assumption does not hold here. See [iteration counts for the other methods](#baseline-iterations).

### Figure 1

[Script](figure1.py) · [Figure](results/figure1.pdf) · [Individual panels](results/figure1_panels/) · [Trial records](results/figure1.json)

We compare classical RANSAC and RANSAC+ at 10% corruption. Each point is the **median of 20 paired trials** (seed 731148). We use separate random streams for each panel, trial, rank and method.

Both methods have a cap of 20,000 iterations per run, including the [rank-50 comparison in Section SM4](../supplement/accuracy.json). Only classical RANSAC in the middle panel reached the cap (100/100 runs).

For classical RANSAC, **Columns** gives the number of observations sampled per candidate. The last four columns refer to RANSAC+, with C = 1.35 throughout.

| Panel | d | RANSAC rank | Columns | RANSAC iterations | C′ | Min. B | B | Iterations T |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Left | 100 | True rank + 1 | 3–65 | 1–98 | 1.4 | 20 | 20–59 | 38–3,490 |
| Middle | 100 | 10 | 10 | 20,000 | 1.5 | 20 | 24 or 48 | 60 or 945 |
| Right | 10,000 | True rank | 2–50 | 1–184 | 1.39 | 16 | 16–59 | 24–3,490 |
| SM4 | 10,000 | 50 | 50–63 | 30–1,677 | 1.39 | 16 | 73 | 19,338 |

The left and right panels use noiseless data with true ranks 2, 10, 20, 30 and 40. At each rank, the smallest nonzero inlier eigenvalue is 0.25 and the remaining nonzero eigenvalues are 1.

**Left panel.** We overestimate the rank by one for classical RANSAC. Since the estimated and true ranks differ, its subspace error is always one. RANSAC+ estimates the rank from the data.

**Middle panel.** We fix the rank at 10 and vary σ² over 10⁻⁵, 10⁻⁴, 10⁻³, 10⁻² and 10⁻¹. Within each trial we scale the same noise sample and keep the data and sampling seeds fixed.

We compute the left singular vectors of the first 250 observations and project the other 250 onto the 50 directions with the smallest singular values. We estimate the common noise variance from all the projected coordinates using (1.4826 × MAD)², where MAD is the median absolute deviation. This variance estimates the operator norm. Multiplying it by d gives the estimated trace.

At each noise level, 19 trials used 32 columns in Stage 1 and 945 batches of 48 columns in Stage 2. The remaining trial used 16 columns and 60 batches of 24.

**Right panel.** We give classical RANSAC the true rank and time the two methods separately, alternating which runs first. The shaded regions show the 25th to 75th percentiles of runtime. We retained the two trials in which RANSAC+ returned an incorrect rank, one at rank 10 and one at rank 30.

<details>
<summary>Timing and implementation details</summary>

We use one thread for linear algebra and time each method from the start of estimation until it returns a basis. This includes both stages of RANSAC+ and the choice of B and T. We exclude data generation, error calculation, plotting and file operations. All runs finished within the 24-hour limit.

Stage 1 computes distances in blocks of 256 coordinates. Since a partial distance is a lower bound on the full distance, we can reject a batch as soon as the median exceeds the threshold. We compute the full distances in borderline cases. We chose the block size and sampling parameters in preliminary timing trials.

</details>

#### Batch sizes by rank

The table shows the RANSAC+ results. For example, `16 × 24 (11)` means that 11 runs used 24 batches of 16 columns each.

| Panel | True rank | Stage 1 size (runs) | Stage 2 size × iterations (runs) | Exact recoveries |
|---|---:|---|---|---:|
| Left | 2 | 2 (16), 4 (4) | 20 × 38 (20) | 20/20 |
| Left | 10 | 16 (20) | 20 × 38 (20) | 20/20 |
| Left | 20 | 32 (20) | 30 × 118 (2), 31 × 133 (18) | 20/20 |
| Left | 30 | 32 (3), 64 (17) | 44 × 592 (1), 45 × 665 (19) | 20/20 |
| Left | 40 | 64 (20) | 59 × 3,490 (20) | 20/20 |
| Right | 2 | 2 (16), 4 (4) | 16 × 24 (20) | 20/20 |
| Right | 10 | 16 (20) | 16 × 24 (11), 17 × 27 (9) | 19/20 |
| Right | 20 | 32 (20) | 30 × 118 (2), 31 × 133 (18) | 20/20 |
| Right | 30 | 32 (8), 64 (12) | 42 × 470 (1), 44 × 592 (2), 45 × 665 (17) | 19/20 |
| Right | 40 | 64 (20) | 59 × 3,490 (20) | 20/20 |
| SM4 | 50 | 64 (20) | 73 × 19,338 (20) | 20/20 |

### Figure 2

[Script](figure2.py) · [Figure](results/figure2.pdf) · [Trial records](results/figure2.json)

Figure 2 examines how the coarse rank changes with the outlier fraction and noise level. We run only Algorithm 4.1, with C = 2, true rank 10 and known noise trace σ². Each cell shows the **mean ratio of coarse rank to true rank over 20 trials**.

We vary ε from 0 to 0.45 in steps of 0.05 and include ε = 0.49. We use the five noise levels from Figure 1 and a noiseless case. Within each trial, all 66 settings share the same underlying observations, replacement order, noise directions and sampling sequence (seed 2025).

There is no iteration cap. Stage 1 stopped after four batches (2, 4, 8 and 16 columns) in 960 runs. The other 360 runs required a fifth batch of 32 columns. The mean rank ratios range from 1.00 to 2.64. All 1,320 runs returned a coarse rank of at least 10.

At ε = 0.2 and σ² = 0.01, for example, 15 trials returned rank 16 and five returned rank 32. The mean rank is 20, giving a ratio of 2.00. See [the comparison with Figure SM1](#comparing-figure-2-and-sm1) for the effect of estimating the noise trace.

## Table 2 and Figure 3

[Script](section5.py) · [LaTeX table](results/table2.tex) · [Figure](results/figure3.pdf) · [Scores and runtimes](results/table2.json) · [Pixel counts by frame](results/table2_counts.npz)

Table 2 compares foreground detection on the [CDnet *snowFall* sequence](https://changedetection.vitalab.usherbrooke.ca/static/dataset/badWeather/snowFall.zip). Figure 3 shows the RANSAC+ result for frame 900.

### Data and fitting

We use the first **3,600 frames** to estimate the background. Each column contains one 720 × 480 grayscale frame. We do not subtract the mean. RPCA uses the original pixel values. The other methods use values divided by 255.

We set the rank to 5 for STE, FMS, GGD and RPCA. RANSAC+ estimates the rank. The seeds are 2026–2030 in Table 2 order. See [iteration counts](#baseline-iterations) for the four competing methods.

For each pixel, we compute the median absolute deviation (MAD) of its intensity across 200 randomly selected frames (seed 2025). The estimated variance is (1.4826 × MAD)². Assuming a diagonal noise covariance, we use the sum of these variances for the trace (74.16575) and their maximum for the operator norm (0.0163611).

With C = 1.15 and C′ = 5, Stage 1 tried batches of 2 and 4 columns and returned rank 4. Stage 2 returned rank 1 after 130,488 iterations with 20 columns per batch, below the cap of 1,000,000.

We use ε = 0.4 only to set the iteration count. Pixel labels do not tell us what fraction of the frames are corrupted. This application does not directly test the assumptions of column corruption and independent Gaussian noise.

### Detection and evaluation

We project each frame onto the estimated background subspace. For each pixel, we compute the absolute difference between its observed and estimated intensity on a scale of 0 to 1.

We compute the MAD of these differences across the frame. A pixel is foreground if its difference exceeds 6 × 1.4826 × MAD. To remove small, isolated detections, we apply a 7 × 7 morphological opening. This first shrinks the detected regions and then expands those that remain.

We tuned C and C′ to improve the F-measure of RANSAC+, then chose the threshold and square size using the same criterion. All methods use the same detection rule. The 140 frames used for tuning (800, 810, …, 2,190) include frame 900 and contribute to the reported scores.

We evaluate all **2,801 labeled frames** from 800 to 3,600, including 870 with foreground and 1,931 with background only. Within the designated region of each frame we count only pixels labeled 255 (foreground) or 0 (background). We sum the counts across frames before computing precision, recall and F-measure.

<details>
<summary>Runtime and implementation details</summary>

We timed one run per method on ARM64 with OpenBLAS 0.3.31 and two threads. Except for RPCA, we represent the frames using the Cholesky factor of their matrix of inner products. This preserves the full space spanned by the frames.

Timing includes converting the estimated basis back to pixel coordinates or rescaling the matrix of inner products for RPCA. It excludes loading the video, common preprocessing, noise estimation, tuning, foreground detection and scoring.

</details>

## Baseline iterations

[Table 1 records](results/table1.json) · [Table 2 records](results/table2.json) · [Implementations](../src/competitors.py)

STE, FMS, GGD and RPCA use all observations per iteration (500 in Table 1 and 3,600 in Table 2). RF samples 100 columns. For RPCA, each rank has its own cap. We count a run once if any rank reached its cap. The five counts for Table 2 correspond to ranks 1 through 5.

| Method | Table 1 iterations | Cap | At cap | Table 2 iterations | Cap | At cap |
|---|---:|---:|---:|---:|---:|---:|
| STE | 1–9 | 200 | 0/180 | 5 | 100 | 0/1 |
| FMS | 1–200 | 200 | 78/180 | 17 | 100 | 0/1 |
| GGD | 1–580 | 1,000 | 0/180 | 142 | 1,000 | 0/1 |
| RPCA | 27–45 | 45 | 35/180 | 15, 15, 16, 14, 16 | 20 | 0/1 |
| RF | 1 | 1,000 | 0/180 | — | — | — |

<details>
<summary>Parameters for the competing methods</summary>

The stopping tolerances are 10⁻⁸ for Table 1 and 10⁻⁴ for Table 2.

- **STE** (Subspace-constrained Tyler's Estimator) uses γ = 10⁻³.
- **FMS** (Fast Median Subspace) uses p = 1 and a minimum denominator of 10⁻¹⁰ for the weights.
- **GGD** (Geodesic Gradient Descent) starts with a step size of 1/d and halves it every 20 iterations.
- **RPCA** (Robust Principal Component Analysis) uses AltProj with β = 1/√max(d, n).
- **RF** (RandomizedFind) uses the supplied rank and a tolerance of 10⁻⁸ for numerical rank and membership tests.

</details>

## Supplementary material

### Figures SM1 and SM2

[Script](supplement_sensitivity.py) · [Figure SM1](../supplement/Pictures_folder/ransac+_2d_sensitivity_fs_rank_.png) · [Figure SM2](../supplement/Pictures_folder/ransac+_2d_sensitivity_error_.png) · [Trial records](../supplement/sensitivity.json)

We vary C and C′ to study their effect on rank and subspace recovery. We use n = 500, d = 100, ε = 0.2 and σ² = 0.01. The ten nonzero inlier eigenvalues are all 1 and the two nonzero outlier eigenvalues are both 10.

We test all 36 pairs on the same 21 independent data sets (seed 20261210, stream 4). Both figures use the same 756 runs with a cap of 20,000 iterations.

| Parameter | Values |
|---|---|
| Stage 1 constant C | 2, 2.5, 3, 4, 5, 6 |
| Stage 2 multiplier C′ | 1, 1.125, 1.25, 1.5, 5/3, 1.875 |

Figure SM1 reports the median coarse rank and the number of trials that recovered the true rank of 10. The color shows the fraction of correct final ranks. Figure SM2 reports the median subspace error and the 25th and 75th percentiles over all 21 trials, including those with an incorrect rank.

For **projected MAD**, we remove the components along the 50 leading left singular vectors. For each row of the residual matrix, we compute (1.4826 × MAD)². We sum these values and divide by d − 50 to estimate the common variance. We multiply this estimate by d for the trace and by (1 + √(d/n))² for the operator norm. Only this study uses the latter adjustment.

The coarse rank and C′ determine the Stage 2 batch size and iteration count.

| Coarse rank | Quantity | C′ = 1 | 1.125 | 1.25 | 1.5 | 5/3 | 1.875 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | Batch size B | 16 | 18 | 20 | 24 | 27 | 30 |
| 16 | Iterations T | 172 | 275 | 439 | 1,123 | 2,285 | 4,669 |
| 32 | Batch size B | 32 | 36 | 40 | 48 | 54 | 60 |
| 32 | Iterations T | 7,540 | 19,793 | 20,000 | 20,000 | 20,000 | 20,000 |

For each C′, Stage 1 returned rank 16 in 100 runs and rank 32 in 26 runs. With the [true noise parameters](#table-sm1), these counts were 115 and 11.

Larger batches are less likely to contain only inliers. At C′ = 1.875, the chance of drawing at least one such batch was 99.00% for batches of 30 columns and 1.15% for batches of 60.

#### Comparing Figure 2 and SM1

Figure 2 reports the mean rank ratio. Figure SM1 reports the median coarse rank. The data models also differ in their covariance eigenvalues. To isolate the effect of estimating the noise trace, we repeated the Figure SM1 trials with the true trace and the same random seeds. All rows below use C = 2, ε = 0.2, σ² = 0.01 and true rank 10.

| Data and noise trace | Runs with rank 16 | Runs with rank 32 | Median coarse rank | Mean rank ratio |
|---|---:|---:|---:|---:|
| Figure 2, true trace | 15 | 5 | 16 | 2.00 |
| Figure SM1, projected MAD | 5 | 16 | 32 | 2.82 |
| Figure SM1, true trace | 17 | 4 | 16 | 1.90 |

Each data set counts once because C′ affects only Stage 2. The last row uses the `known` results under `sensitivity` in [noise.json](../supplement/noise.json).

### Table SM1

[Script](supplement_noise.py) · [Trial records](../supplement/noise.json)

We repeated the 756 runs in Figures SM1 and SM2 using the true noise parameters. In both cases, runs reached the cap of 20,000 iterations exactly when the coarse rank was 32 and C′ ≥ 1.25. All runs contribute to the median error.

| Noise parameters | At cap | Correct final rank | Median subspace error |
|---|---:|---:|---:|
| Projected MAD as in Figures SM1 and SM2 | 104/756 | 666/756 | 0.1264 |
| True trace and operator norm | 44/756 | 712/756 | 0.1297 |

Using the true noise parameters increased the rank recovery rate from 88.1% to 94.2%. The median subspace error changed little.

### Additional checks

The [Section SM4 script](supplement_accuracy.py) extends the runtime comparison to rank 50, where both methods recovered the subspace in all 20 trials. It also repeats the Table 1 sampling at 30%, 35% and 40% corruption. We use the outlier labels only afterward to [count the inliers in each batch](../supplement/accuracy.json).

The [noise comparison](supplement_noise.py) uses the same data and seeds for estimated and true noise parameters. In the middle panel of Figure 1, both choices gave the same rank and subspace error in all 100 runs.
