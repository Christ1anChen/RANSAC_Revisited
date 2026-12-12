# Experimental settings

[Reproduction commands and saved results](../README.md) · [Supplementary material](../supplement/ex_supplement.tex)

## Estimator and reporting conventions

Algorithm 4.1 starts with two columns and doubles the batch size. It compares the median residual on the other observations with $C\sqrt{\operatorname{tr}(\Sigma_\xi)}$. It returns the dimension of the accepted span, $\hat r=\operatorname{rank}(X_B)$. Figure 2 stops at this stage.

In Algorithm 4.2, each batch is sampled uniformly without replacement. The trials are independent across batches. For a batch of size $B$, the algorithm compares the singular values of $\widehat X_j/\sqrt B$ with the threshold in (4.6), selects the smallest admissible rank and keeps the first minimizing batch. All two-stage experiments use this spectral selection rule.

The supplementary sampling-rule check uses (4.4)–(4.5). For the practical experiments, write $m=\lfloor n\epsilon\rfloor$ and $p_B=\binom{n-m}{B}/\binom{n}{B}$. The draw count is the smallest positive integer $T$ such that $(1-p_B)^T\leq\delta$, subject to the specified cap. This controls the chance of sampling an all-inlier batch before capping. It does not guarantee recovery. All capped fits enter the reported results. The per-trial JSON records include the tested first-stage batch sizes, the second-stage budgets and cap indicators.

The subspace error is the spectral norm of the difference of the two orthogonal projectors. It equals one for unequal dimensions. We count a noiseless recovery as exact at error below $10^{-7}$. Table 1 uses $10^{-10}$ for boldface. SM1 separately measures final **rank** recovery.

## Main synthetic model

[synthetic.py](synthetic.py) generates orthogonal clean and outlier subspaces using a Gaussian QR factorization. Table 1 and Figures 1–2 use $n=500$, $d=100$ and $r^\star=10$ except for the explicit panel changes below. The nonzero clean eigenvalues are nine ones and $0.25$. Both outlier eigenvalues are $5$. The observations in each subspace are independent centered Gaussians. A uniform permutation determines which columns are replaced. Gaussian noise, when present, is added to every column after replacement.

This model is a selected stress test. Separate pilot trials screened spectra for large errors from STE, FMS, GGD and RF and checked RANSAC+ rank recovery and error under Gaussian noise. The results describe this choice of spectra. All methods use the same observations within each reported trial.

### Table 1

[table1.py](table1.py) runs 20 trials at each corruption level from 0% to 40% in steps of 5%. It uses seed 731147 and stream 4. Rates within a trial share clean data, outliers and replacement order. Methods receive distinct random streams keyed by the trial and replacement count. Each entry is the median projector error.

RANSAC+ uses zero noise inputs, $C=1$, $\delta=0.01$ and

$$
B=\max\{26,\min(\lceil\hat r/(1-2\epsilon)\rceil,\lceil 2.55\hat r\rceil)\}.
$$

| Corruption | 0% | 5% | 10% | 15% | 20% | 25% | 30% | 35% | 40% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Batch size | 26 | 26 | 26 | 26 | 26 | 26 | 30 | 31 | 31 |
| Draws | 1 | 16 | 75 | 353 | 1,802 | 10,223 | 200,000 | 200,000 | 200,000 |
| RANSAC+ exact recoveries | 20 | 20 | 20 | 20 | 20 | 20 | 17 | 2 | 0 |

Both RANSAC methods have a cap of 200,000 hypotheses. RANSAC+ reached it in every fit at 30%, 35% and 40%. Classical RANSAC never reached it. It receives the true rank, uses an angular tolerance of $10^{-7}$ radians and stops at a strict majority.

The other methods also receive rank ten. STE and FMS use at most 200 iterations, GGD uses 1,000, and RPCA uses 45 per rank. Their stopping tolerance is $10^{-8}$. RF uses the fixed-rank implementation, tolerance $10^{-8}$ and at most 1,000 samples of 100 columns. The data span at most 12 dimensions, outside RF's full-rank assumption. The JSON lists all parameters and actual iteration counts.

### Figure 1

[figure1.py](figure1.py) uses seed 731148, separate streams by panel, trial, rank and role, and 20 paired trials per point. All panels use $\epsilon=0.10$, $C=1.35$ and $B=\max(B_{\min},\lceil C'\hat r\rceil)$. The left and right panels are noiseless. They vary the rank over 2, 10, 20, 30 and 40 and retain one clean eigenvalue of $0.25$ and unit variance in the remaining directions.

| Panel | Ambient dimension | Rank given to RANSAC | Minimum batch | $C'$ | $\delta$ | Cap per method |
|---|---:|---|---:|---:|---:|---:|
| Left | 100 | $r^\star+1$ | 20 | 1.4 | 0.01 | 2,000,000 |
| Middle | 100 | 10 | 20 | 1.5 | 0.001 | 10,000 |
| Right | 10,000 | $r^\star$ | 16 | 1.39 | 0.01 | 2,000,000 |

The first two panels report median projector errors. The middle panel pairs each trial across $\sigma^2=10^{-5},10^{-4},10^{-3},10^{-2},10^{-1}$ with covariance $(\sigma^2/d)I_d$. The lower 50 left singular vectors fitted on the first 250 observations give the directions for the remaining 250 observations. With $\hat v$ the squared Gaussian-scaled median absolute deviation (MAD) of the pooled scores, RANSAC+ uses $d\hat v$ and $\hat v$ as the trace and operator norm. Classical RANSAC uses 0.1 radians and ran all 10,000 hypotheses in every noisy fit. No other Figure 1 fit reached its cap.

The right panel shows median wall times with the 25th–75th percentiles for each method. Fits run serially with one BLAS thread. Timing includes parameter-dependent budget selection and fitting and excludes data generation, scoring, plotting and file operations. The first-stage median test accumulates noiseless residuals in blocks of 256 rows. All timed fits are included, including the two RANSAC+ rank errors at ranks 10 and 30.

### Figure 2

[figure2.py](figure2.py) uses seed 2025, $C=2$ and the known trace $\operatorname{tr}(\Sigma_\xi)=\sigma^2$. Each cell is the mean of $\hat r/r^\star$ over 20 trials. Trials share observations and draws across the 66 cells. The JSON separates accepted batch sizes from the returned ranks.

## Table 2 and Figure 3

[section5.py](section5.py) reads the [CDnet snowFall sequence](https://changedetection.vitalab.usherbrooke.ca/static/dataset/badWeather/snowFall.zip). It fits frames 1–3,600 at native resolution in grayscale without centering, using the full frame span for STE, FMS, GGD and RANSAC+. RPCA thresholds the original pixel entries. All four competitors receive rank five.

RANSAC+ estimates a diagonal noise covariance by temporal pixelwise MAD on 200 frames drawn with seed 2025. Fit seeds are 2026–2030 in the order shown in Table 2. With $C=1.15$, $C'=5$, $\epsilon=0.4$ and $\delta=0.01$, the fit returned coarse rank 4 and final rank 1. It used 130,488 batches of size 20, below the cap of 1,000,000. The corruption parameter controls the budget. The video is an empirical application outside the theoretical model.

All methods threshold absolute reconstruction residuals at six times the Gaussian-scaled framewise MAD and apply a square $7\times7$ opening. Calibration first selected the RANSAC+ parameters and then the common detector by pooled RANSAC+ F-measure on frames 800, 810, …, 2,190. The 140 calibration frames include frame 900 in Figure 3 and are part of the reported 2,801 annotated frames (800–3,600). This includes background-only frames. Scores pool counts in the spatial ROI using labels 255 and 0 and ignoring 50, 85 and 170. The saved NPZ records the frame IDs, method order, count order and pixel counts.

Table 2 reports a single fit time per method. It excludes frame loading, common preprocessing, noise estimation, calibration, mask generation and scoring. The raw video is downloaded separately.

## Supplementary material

- [Sensitivity and sampling](supplement_sensitivity.py) uses seed 20261210, stream 4, and 21 paired trials on the six-by-six grid. The sensitivity model retains unit inlier variances, outlier variances 10, $n=500$, $d=100$, $\epsilon=0.2$ and $\sigma^2=0.01$. A projected MAD estimate removes 50 leading directions and uses the factor $(1+\sqrt{d/n})^2$ for the operator input. The practical cap is 2,000 draws. SM1 shows the median coarse rank and final rank recovery count. SM2 reports the median projector error and its quartiles. The uncapped reference uses stream 1, $n=2000$, $\epsilon=0.01$, $C=K=1$ and the known noise inputs.
- [Accuracy and caps](supplement_accuracy.py) extends the Figure 1 runtime protocol to rank 50 with 20 new paired trials. It replays the 60 Table 1 sampling sequences at 30%, 35% and 40% corruption. Synthetic labels are used only to count replacements after sampling.
- [Noise inputs](supplement_noise.py) pairs all 100 noisy Figure 1 fits and all 756 sensitivity fits with the generating noise inputs. It also isolates the effect of the operator multiplier for SM1 and SM2. The paired runs reuse observations and fit seeds.
