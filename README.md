# RANSAC Revisited

Python implementation and experiments for *RANSAC Revisited: An Improved Algorithm for Robust Subspace Recovery under Adversarial and Noisy Corruptions*.

[RANSAC+](src/ransac_plus.py) estimates the dimension and an orthonormal basis for a linear subspace. It implements Algorithms 4.1 and 4.2. The [comparison methods](src/competitors.py) are STE, FMS, GGD, RPCA, RandomizedFind and classical RANSAC. Each column of the input matrix is an observation.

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

## Setup

Run the commands below from the repository root. The saved experiments used Python 3.12. The tests check the estimators and recalculate reported statistics from the saved trials. They do not download video data.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s test
```

## Reproduction

New runs write to `reproduced/` and `reproduced/supplement/` by default. Use `--output-dir` to choose another directory. The saved results in `test/results/` and `supplement/` remain available for comparison.

### Redraw figures from the saved trials

```sh
python test/figure1.py --plot-only
python test/figure2.py --plot-only
python test/supplement_sensitivity.py --plot-only
```

Each command reads the JSON in the output directory if present and otherwise reads the corresponding saved record. Figure 3 requires the video sequence.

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

- Table 1 and Figure 1 support `--resume` after an interruption. Run timing experiments one at a time. The Figure 1 and rank-50 timings use one BLAS thread and alternate which method runs first. Times depend on hardware and system load.
- Section 5 uses the CDnet 2014 *badWeather/snowFall* sequence. The `--download` option fetches and checks the official archive if the sequence is absent. For an existing copy, use `--data-dir /path/to/snowFall`. The raw frames are excluded from version control.
- The accuracy and noise checks use the saved paper trials by default. To check a fresh run instead, pass `--results-dir reproduced` to both commands and `--sensitivity-dir reproduced/supplement` to the noise check.
