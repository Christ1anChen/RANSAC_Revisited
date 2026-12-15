# RANSAC Revisited

*An Improved Algorithm for Robust Subspace Recovery under Adversarial and Noisy Corruptions*

Guixian Chen, Jianhao Ma and Salar Fattahi

[Paper on arXiv](https://arxiv.org/abs/2504.09648) · [Quick start](#quick-start) · [Results](#results) · [Experimental settings](test/README.md) · [Reproduce the experiments](#reproduction) · [Citation](#citation) · [MIT license](LICENSE)

[RANSAC+](src/ransac_plus.py) recovers a low-dimensional subspace from noisy data with outliers. It estimates the rank directly from the data.

We provide Python implementations of RANSAC+ (Algorithms 4.1 and 4.2) and [six competing methods](src/competitors.py). The numbering and experimental settings follow the revised manuscript and may differ from the first version on arXiv.

[![Figure 1 compares classical RANSAC and RANSAC+ at 10% corruption. The panels show the effect of overestimating the rank, the effect of Gaussian noise and the runtime as the true rank increases.](test/results/figure1.png)](test/results/figure1.pdf)

*Figure 1. Classical RANSAC and RANSAC+ at 10% corruption. Each point shows the median over 20 paired trials. The shaded regions show the 25th to 75th percentiles of runtime.* [Experimental settings](test/README.md#figure-1)

## Quick start

From the repository root, use Python 3.12 to install the [dependencies](requirements.txt), check the saved results and redraw Figure 1.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s test
python test/report.py
python test/figure1.py --plot-only
```

The [report](test/report.py) summarizes the synthetic experiments and recomputes the scores in Table 2 from saved pixel counts. No video download is needed. The last command saves Figure 1 to `reproduced/figure1.png`. These checks also [run automatically](.github/workflows/tests.yml) on each push and pull request.

For a short experiment, run `python test/figure2.py` and compare `reproduced/figure2.json` with the [saved results](test/results/figure2.json).

### Fit a subspace to your data

Each column of the d × n matrix `X` is one observation. Here we draw 2,000 points from a three-dimensional subspace of ℝ²⁰ and replace 20 of them with outliers.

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
print(rank)  # 3
```

The function returns an orthonormal basis, the estimated rank and the runtime in seconds. The optional `stats` dictionary records the coarse rank, batch sizes and iteration count.

Set `eps` to an upper bound on the fraction of outliers. Use the trace of the noise covariance matrix for `noise_trace` and its largest eigenvalue for `noise_op_norm`. For independent noise with variance `v` in each of d coordinates, these values are `d*v` and `v`.

By default, RANSAC+ chooses the Stage 2 batch size and iteration count using (4.4)–(4.5). If no batch size satisfies these conditions, the function raises `InsufficientSamplesError`. You can set `n_trials` to choose the iteration count directly. The paper's experiments use the [sampling rule in Section SM1](test/README.md#batch-size-and-iteration-count).

## Results

| Experiment | Script | Saved output | Trial records |
|---|---|---|---|
| [Table 1](test/README.md#table-1) | [table1.py](test/table1.py) | [LaTeX](test/results/table1.tex) | [Errors and iteration counts](test/results/table1.json) |
| [Figure 1](test/README.md#figure-1) | [figure1.py](test/figure1.py) | [PDF](test/results/figure1.pdf) · [PNG](test/results/figure1.png) · [Individual panels](test/results/figure1_panels/) | [Errors, ranks and runtimes](test/results/figure1.json) |
| [Figure 2](test/README.md#figure-2) | [figure2.py](test/figure2.py) | [PDF](test/results/figure2.pdf) · [PNG](test/results/figure2.png) | [Batch sizes and ranks](test/results/figure2.json) |
| [Table 2 and Figure 3](test/README.md#table-2-and-figure-3) | [section5.py](test/section5.py) | [LaTeX](test/results/table2.tex) · [PDF](test/results/figure3.pdf) · [PNG](test/results/figure3.png) | [Scores and runtimes](test/results/table2.json) · [Pixel counts](test/results/table2_counts.npz) |
| [Figures SM1 and SM2](test/README.md#figures-sm1-and-sm2) | [supplement_sensitivity.py](test/supplement_sensitivity.py) | [SM1](supplement/Pictures_folder/ransac+_2d_sensitivity_fs_rank_.png) · [SM2](supplement/Pictures_folder/ransac+_2d_sensitivity_error_.png) | [Ranks and errors](supplement/sensitivity.json) |
| [Table SM1](test/README.md#table-sm1) | [supplement_noise.py](test/supplement_noise.py) | Estimated and true noise parameters | [Paired trials](supplement/noise.json) |
| [Section SM4](test/README.md#additional-checks) | [supplement_accuracy.py](test/supplement_accuracy.py) | Rank 50 and iteration caps | [Runtimes and batch counts](supplement/accuracy.json) |

See [Experimental settings](test/README.md) for the data models, random seeds, stopping rules and evaluation criteria. The [supplementary LaTeX source](supplement/ex_supplement.tex) uses the shared SIAM files from the main article.

## Reproduction

The scripts save new results in `reproduced/` and `reproduced/supplement/`. Use `--output-dir` to choose another folder. The original results remain in `test/results/` and `supplement/`.

### Redraw figures from the saved trials

```sh
python test/figure1.py --plot-only
python test/figure2.py --plot-only
python test/supplement_sensitivity.py --plot-only
```

Each script looks for a JSON file in its output folder first. If none exists, it uses the paper's saved trials. It prints the path to the file it reads. Figure 3 requires the video.

### Run the experiments

```sh
python test/table1.py
python test/figure1.py
python test/figure2.py
python test/section5.py --download
python test/supplement_sensitivity.py
python test/supplement_accuracy.py --results-dir reproduced
python test/supplement_noise.py --results-dir reproduced --sensitivity-dir reproduced/supplement
python test/report.py --results-dir reproduced --supplement-dir reproduced/supplement
```

Section 5 uses the CDnet 2014 *badWeather/snowFall* sequence. The script downloads and verifies the archive if the frames are missing. If you have a local copy, replace `--download` with `--data-dir /path/to/snowFall`.

To resume an interrupted Table 1 or Figure 1 run, add `--resume` and use the same Python environment. Run the timing experiments one at a time, as other processes can affect the measurements.

The last three commands use your new results. Omit their directory options to use the saved results from the paper.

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
