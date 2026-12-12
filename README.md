# RANSAC Revisited

*An Improved Algorithm for Robust Subspace Recovery under Adversarial and Noisy Corruptions*

Guixian Chen, Jianhao Ma and Salar Fattahi

[arXiv:2504.09648](https://arxiv.org/abs/2504.09648) · [Quick start](#quick-start) · [Experimental settings](test/README.md) · [Reproduction](#reproduction) · [Citation](#citation) · [MIT license](LICENSE)

[RANSAC+](src/ransac_plus.py) estimates the rank and an orthonormal basis of a linear subspace from noisy observations with outliers. Each column of the input matrix is one observation. The [comparison methods](src/competitors.py) are STE, FMS, GGD, RPCA, RandomizedFind and classical RANSAC.

The code implements Algorithms 4.1 and 4.2 of the revised manuscript. Numbering and experimental settings may differ from arXiv v1.

[![Figure 1 compares RANSAC and RANSAC+ at 10% corruption. The panels show subspace error with an overestimated rank, error under Gaussian noise and runtime as the true rank increases.](test/results/figure1.png)](test/results/figure1.pdf)

*Figure 1. Each point is the median of 20 paired trials. Both methods have a cap of 20,000 hypotheses per fit in all three panels. RANSAC+ uses δ = 0.01 throughout. Shading in the runtime panel shows the 25th–75th percentiles.*

## Quick start

From the repository root, use Python 3.12 to install the [pinned dependencies](requirements.txt) and check the saved results.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s test
python test/report.py
python test/figure1.py --plot-only
```

The [report](test/report.py) prints the high-corruption results in Table 1, runtimes and recovery counts through rank 50, the coarse ranks in Figure 2 and SM1, and the effect of the noise estimates. It also recomputes Table 2 from per-frame pixel counts. These checks require no video download. The [test workflow](.github/workflows/tests.yml) runs them on pushes and pull requests.

Open `reproduced/figure1.png` to see the redrawn figure. For a short end-to-end experiment, run `python test/figure2.py` and compare `reproduced/figure2.json` with the [saved trials](test/results/figure2.json).

### Fit a subspace to your data

For a matrix `X` of shape `(d, n)`, supply an upper bound `eps` on the fraction of corrupted columns and the trace and operator norm of the noise covariance. In this noiseless example, 20 of the 2,000 observations are outliers.

```python
import numpy as np
from src.ransac_plus import RANSAC_PLUS

rng = np.random.default_rng(2025)
X = rng.normal(size=(20, 3)) @ rng.normal(size=(3, 2000))
X[:, :20] = rng.normal(size=(20, 20))

stats = {}
basis, rank, seconds = RANSAC_PLUS(
    X, eps=0.01, noise_trace=0, noise_op_norm=0, seed=2025, stats=stats
)
print(rank, stats["coarse_rank"], stats["batch_size"], stats["draws"])
```

The fit returns an orthonormal basis and estimates rank 3. The dictionary records the first-stage batch sizes and coarse rank separately, along with the second-stage batch size and draw count.

The default sampling rule follows (4.4)–(4.5). It raises `InsufficientSamplesError` when no batch size is feasible, as happens at n = 500 and ε = 0.2 with the default parameters. For a fixed budget, supply `n_trials`. The [experimental settings](test/README.md#estimator-and-reporting-conventions) explain the capped budgets used in the paper and the assumptions behind them.

## Results

| Paper | Script | Saved output | Trial records |
|---|---|---|---|
| Table 1 | [table1.py](test/table1.py) | [LaTeX](test/results/table1.tex) | [Errors and iteration counts](test/results/table1.json) |
| Figure 1 | [figure1.py](test/figure1.py) | [PDF](test/results/figure1.pdf) · [PNG](test/results/figure1.png) · [Panels](test/results/figure1_panels/) | [Paired trials and timings](test/results/figure1.json) |
| Figure 2 | [figure2.py](test/figure2.py) | [PDF](test/results/figure2.pdf) · [PNG](test/results/figure2.png) | [Batch sizes and ranks](test/results/figure2.json) |
| Table 2 and Figure 3 | [section5.py](test/section5.py) | [LaTeX](test/results/table2.tex) · [PDF](test/results/figure3.pdf) · [PNG](test/results/figure3.png) | [Scores and timings](test/results/table2.json) · [Pixel counts](test/results/table2_counts.npz) |
| Figures SM1 and SM2 | [supplement_sensitivity.py](test/supplement_sensitivity.py) | [SM1](supplement/Pictures_folder/ransac+_2d_sensitivity_fs_rank_.png) · [SM2](supplement/Pictures_folder/ransac+_2d_sensitivity_error_.png) | [Sensitivity grid and sampling rule](supplement/sensitivity.json) |
| Supplementary accuracy checks | [supplement_accuracy.py](test/supplement_accuracy.py) | Rank 50 and Table 1 iteration caps | [Timings and batch counts](supplement/accuracy.json) |
| Supplementary noise checks | [supplement_noise.py](test/supplement_noise.py) | Estimated and known noise inputs | [Paired trials](supplement/noise.json) |

See [Experimental settings](test/README.md) for the data models, seeds, parameter choices, caps and evaluation protocol. The [supplementary LaTeX source](supplement/ex_supplement.tex) uses the article's shared SIAM files.

## Reproduction

New runs write to `reproduced/` and `reproduced/supplement/` by default. Use `--output-dir` to choose another directory. The saved results in `test/results/` and `supplement/` remain available for comparison.

### Redraw figures from the saved trials

```sh
python test/figure1.py --plot-only
python test/figure2.py --plot-only
python test/supplement_sensitivity.py --plot-only
```

Each command prints the source file it reads. It first looks for the JSON in the output directory, then falls back to the saved paper trials. It checks the protocol and recomputes the plotted statistics. To skip an older local run, point `--output-dir` to an empty directory. Figure 3 requires the video sequence.

### Run the experiments

```sh
python test/table1.py
python test/figure1.py
python test/figure2.py
python test/section5.py --download
python test/supplement_sensitivity.py
python test/supplement_accuracy.py
python test/supplement_noise.py
```

- Table 1 and Figure 1 support `--resume` after an interruption. Resume in the same numerical environment so that a single record describes the whole run. Run timing experiments one at a time. The Figure 1 and rank-50 timings use one BLAS thread and alternate which method runs first. Times depend on hardware and system load.
- Section 5 uses the CDnet 2014 *badWeather/snowFall* sequence. The `--download` option fetches and checks the official archive if the sequence is absent. For an existing copy, use `--data-dir /path/to/snowFall`. The raw frames are excluded from version control.
- The accuracy and noise checks use the saved paper trials by default. To check a fresh run instead, pass `--results-dir reproduced` to both commands and `--sensitivity-dir reproduced/supplement` to the noise check.

After rerunning all experiments and both checks on the new trials, use `python test/report.py --results-dir reproduced --supplement-dir reproduced/supplement` to summarize them.

## Citation

If you use this code or the saved results, please cite the [paper](https://arxiv.org/abs/2504.09648).

```bibtex
@article{chen2025ransac,
  title={RANSAC Revisited: An Improved Algorithm for Robust Subspace Recovery under Adversarial and Noisy Corruptions},
  author={Chen, Guixian and Ma, Jianhao and Fattahi, Salar},
  journal={arXiv preprint arXiv:2504.09648},
  year={2025}
}
```
