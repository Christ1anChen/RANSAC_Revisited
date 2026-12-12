"""Reproduce manuscript Table 2 and Figure 3 on CDnet 2014 badWeather/snowFall.

    python test/section5.py --download
    python test/section5.py

The five methods fit frames 1–3,600 in grayscale at native resolution.
All use the same foreground detector on frames 800–3,600, including empty
scenes. Figure 3 uses frame 900. The settings were calibrated on 140 of
these frames. The experiment uses the fixed values reported in the supplement.
"""

import argparse
from hashlib import file_digest
from importlib.metadata import version
from itertools import batched
import json
from math import ceil, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlretrieve
from zipfile import ZipFile

from experiment_utils import (
    DELTA,
    ROOT,
    REPRODUCED,
    configure_threads,
    numerical_environment,
    practical_trials,
)

if __name__ == "__main__":
    configure_threads(2)

import numpy as np
from PIL import Image
from scipy import linalg, ndimage
from scipy.linalg.blas import dsyrk

from src.competitors import FMS, GGD, RPCA, STE
from src.ransac_plus import InsufficientSamplesError, RANSAC_PLUS, fine_threshold

URL = "https://changedetection.vitalab.usherbrooke.ca/static/dataset/badWeather/snowFall.zip"
SHA256 = "3f3bde5e34e8ad3ee913030c94dac6537e0d0ce8b996dff43e1f92df16efceaf"
DATA = ROOT / "data/CDnet/badWeather/snowFall"
WIDTH, HEIGHT, FRAMES = 720, 480, 3600
EXAMPLE = 900
SEED = 2025
METHODS = ("STE", "FMS", "GGD", "RPCA", "RANSAC+")
BASELINE_RANK = 5
COARSE_CONSTANT, BATCH_MULTIPLIER = 1.15, 5
MAD_SCALE, NOISE_FRAMES = 1.4826, 200
MAD_MULTIPLIER, OPENING_SIZE = 6, 7
EPSILON, DRAW_CAP = 0.4, 1_000_000
CALIBRATION_FRAMES = np.arange(800, 2200, 10)
PREPROCESSING = (
    "Native grayscale frames without centering. STE, FMS, GGD and RANSAC+ use full frame-span "
    "coordinates for intensities divided by 255. RPCA uses the original pixel units. "
    "All methods evaluate residuals on intensities divided by 255."
)
TIMING_SCOPE = (
    "Wall-clock seconds for one fit per method, including mapping the basis back to pixels "
    "where needed and converting the Gram matrix for RPCA. Excludes frame loading, shared "
    "preprocessing, RANSAC+ noise estimation, calibration, mask generation and scoring."
)


def fetch(folder):
    if folder.is_dir() and (folder / "temporalROI.txt").is_file():
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as staging:
        archive = Path(staging) / "snowFall.zip"
        print("Downloading the official CDnet snowFall sequence.", flush=True)
        urlretrieve(URL, archive)
        with archive.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError("The downloaded archive differs from the verified CDnet snowFall release.")
        with ZipFile(archive) as source:
            source.extractall(staging)
        (Path(staging) / "snowFall").rename(folder)


def grayscale(path):
    with Image.open(path) as image:
        if image.size != (WIDTH, HEIGHT):
            raise ValueError(f"Expected a {WIDTH} by {HEIGHT} image at {path}, found {image.size}")
        return np.asarray(image.convert("L"))


def load_frames(folder, work):
    # A byte per pixel keeps the whole original sequence accessible during AltProj.
    pixels = np.lib.format.open_memmap(
        work / "pixels.npy", mode="w+", dtype=np.uint8, shape=(WIDTH * HEIGHT, FRAMES), fortran_order=True
    )
    for index in range(FRAMES):
        pixels[:, index] = grayscale(folder / "input" / f"in{index + 1:06d}.jpg").ravel()
    pixels.flush()
    return pixels


def frame_coordinates(pixels):
    """Return R with R.T @ R = X.T @ X for X = pixels/255, in float64.

    The complete frame span is represented, including all directions of the
    snow and foreground. Double-precision sums of the raw byte products are
    exact for this frame size. AltProj still operates on the original pixels.
    """
    n = pixels.shape[1]
    gram = np.zeros((n, n), dtype=np.float64, order="F")
    for start in range(0, len(pixels), 4096):
        tile = np.asfortranarray(pixels[start : start + 4096], dtype=np.float64)
        gram = dsyrk(1.0, tile, trans=1, beta=1.0, c=gram, overwrite_c=1)
    return linalg.cholesky(gram, lower=False, overwrite_a=True, check_finite=False) / 255.0


def pixel_noise(pixels, seed):
    """Trace and operator norm of the diagonal temporal-MAD covariance estimate."""
    cols = np.sort(
        np.random.default_rng(seed).choice(pixels.shape[1], min(NOISE_FRAMES, pixels.shape[1]), replace=False)
    )
    trace, op = 0.0, 0.0
    for start in range(0, len(pixels), 4096):
        sample = pixels[start : start + 4096, cols].astype(np.float64) / 255.0
        center = np.median(sample, axis=1, keepdims=True)
        sigma = MAD_SCALE * np.median(np.abs(sample - center), axis=1)
        trace += sigma @ sigma
        op = max(op, float(np.max(sigma**2)))
    return float(trace), op


def lift_basis(pixels, coords, basis):
    # X = Q R, so Q U = X (R^{-1} U). Form only the few fitted pixel directions.
    weights = linalg.solve_triangular(coords, basis, lower=False, check_finite=False) / 255.0
    result = np.empty((len(pixels), basis.shape[1]))
    for start in range(0, len(pixels), 4096):
        block = slice(start, start + 4096)
        result[block] = pixels[block].astype(np.float64) @ weights
    return result


def baseline_options(ambient):
    """Use the same native dimension and parameter values for fitting and reporting."""
    return {
        "STE": dict(T_max=100, tau=1e-4, gamma=1e-3),
        "FMS": dict(T_max=100, tau=1e-4, p=1.0, epsilon=1e-10),
        "GGD": dict(T_max=1000, tau=1e-4, K=20, s=1 / ambient),
        "RPCA": dict(T_max=20, tau=1e-4, beta=1 / sqrt(ambient)),
    }


def baseline_protocol(ambient):
    options = baseline_options(ambient)
    rpca = options["RPCA"]
    rpca.update(
        algorithm="stagewise AltProj",
        T_max_per_rank=rpca.pop("T_max"),
        arithmetic="native pixel residuals and float64 temporal Gram",
    )
    return {"rank": BASELINE_RANK, **options}


def fit_plus(coords, ambient, noise, info):
    n = coords.shape[1]
    trace, op = noise

    def sampling_plan(coarse_rank):
        if coarse_rank == n and ambient > n:
            raise InsufficientSamplesError("Stage 1 exhausted the sequence")
        batch = ceil(BATCH_MULTIPLIER * coarse_rank)
        if batch > n:
            raise InsufficientSamplesError("Stage 2 batch exceeds the sequence length")
        return batch, practical_trials(n, int(EPSILON * n), batch, DRAW_CAP, delta=DELTA)

    fitted, _, _ = RANSAC_PLUS(
        coords,
        EPSILON,
        trace,
        op,
        C=COARSE_CONSTANT,
        delta=DELTA,
        sampling_plan=sampling_plan,
        seed=info["seed"],
        stats=info,
    )
    draws = info.pop("draws")
    info.update(
        coarse_constant=COARSE_CONSTANT,
        coarse_threshold=COARSE_CONSTANT * sqrt(trace),
        hypotheses=draws,
        cap=DRAW_CAP,
        cap_reached=draws == DRAW_CAP,
        fine_threshold=fine_threshold(trace, op, info["batch_size"]),
    )
    return fitted


def fit_method(name, pixels, coords, noise, seed):
    ambient = pixels.shape[0]
    fit_seed = seed + 1 + METHODS.index(name)
    info = {"seed": fit_seed}
    options = baseline_options(ambient)
    start = perf_counter()
    if name == "RPCA":
        # AltProj's hard threshold acts on individual pixel entries. Scaling all
        # intensities by 255 scales both sides of that threshold by 255.
        gram = (coords.T @ coords) * 255.0**2
        basis, _ = RPCA(pixels, BASELINE_RANK, seed=fit_seed, sample_gram=gram, stats=info, **options[name])
    else:
        if name == "RANSAC+":
            fitted = fit_plus(coords, ambient, noise, info)
        else:
            estimator = {"STE": STE, "FMS": FMS, "GGD": GGD}[name]
            if name == "STE":
                options[name]["ambient_dimension"] = ambient
            fitted, _ = estimator(coords, BASELINE_RANK, seed=fit_seed, stats=info, **options[name])
        basis = lift_basis(pixels, coords, fitted)
    info.update(rank=basis.shape[1], fit_seconds=perf_counter() - start)
    if not np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=2e-5, rtol=0):
        raise ValueError(f"{name} returned a nonorthonormal pixel basis")
    return basis, info


def foreground_mask(magnitude):
    mad = np.median(np.abs(magnitude - np.median(magnitude)))
    detected = magnitude > MAD_MULTIPLIER * MAD_SCALE * mad
    # Neutral borders keep the square morphological opening valid at the frame edges.
    eroded = ndimage.minimum_filter(detected, size=OPENING_SIZE, mode="constant", cval=True)
    return ndimage.maximum_filter(eroded, size=OPENING_SIZE, mode="constant", cval=False)


def scores(counts):
    tp, fp, fn, tn = map(int, counts)
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f_measure": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def annotated_frames(folder, frame_ids):
    """Read each label image once and include every annotated frame, even empty scenes."""
    roi = grayscale(folder / "ROI.bmp") > 0
    for frame in frame_ids:
        labels = grayscale(folder / "groundtruth" / f"gt{frame:06d}.png")
        truth, static = (labels == 255) & roi, (labels == 0) & roi
        positives, negatives = np.count_nonzero(truth), np.count_nonzero(static)
        if positives + negatives:
            yield frame, truth, static, positives, negatives


def evaluate(pixels, bases, folder):
    """Pool the same labeled pixels for every method in the published method order."""
    first, last = map(int, (folder / "temporalROI.txt").read_text().split())
    candidates = range(max(1, first), min(pixels.shape[1], last) + 1)
    methods = [name for name in METHODS if name in bases]
    if len(methods) != len(bases) or not methods:
        raise ValueError("Expected at least one known method for video evaluation.")
    counts = np.empty((len(candidates), len(methods), 4), dtype=np.int64)
    frames = []
    example = None
    for masks in batched(annotated_frames(folder, candidates), 8):
        offset = len(frames)
        ids = np.array([frame for frame, *_ in masks])
        frames.extend(ids)
        points = pixels[:, ids - 1].astype(np.float64) / 255.0
        for method_index, method in enumerate(methods):
            basis = bases[method]
            background = basis @ (basis.T @ points)
            magnitudes = np.asfortranarray(np.abs(points - background))
            for j, (frame, truth, static, positives, negatives) in enumerate(masks):
                magnitude = magnitudes[:, j].reshape(HEIGHT, WIDTH)
                pred = foreground_mask(magnitude)
                tp, fp = np.count_nonzero(pred & truth), np.count_nonzero(pred & static)
                counts[offset + j, method_index] = tp, fp, positives - tp, negatives - fp
                if frame == EXAMPLE and method == "RANSAC+":
                    original = points[:, j].reshape(HEIGHT, WIDTH).copy()
                    overlay = np.repeat(original[:, :, None], 3, axis=2)
                    overlay[pred & truth] = (0, 1, 0)
                    overlay[pred & static] = (1, 0, 0)
                    overlay[~pred & truth] = (0, 0, 1)
                    example = (
                        original,
                        background[:, j].reshape(HEIGHT, WIDTH).clip(0, 1),
                        magnitude.copy(),
                        truth,
                        pred,
                        overlay,
                    )
        if len(frames) % 400 == 0:
            print(f"Scored {len(frames)} annotated frames.", flush=True)
    if EXAMPLE not in frames:
        raise ValueError(f"Frame {EXAMPLE} is outside the selected annotated frames.")
    return (first, last), np.asarray(frames, dtype=np.int64), counts[: len(frames)], example


def figure3(panels, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = (
        f"Original Frame #{EXAMPLE}",
        "Recovered Background",
        "Recovered Foreground",
        f"Ground Truth #{EXAMPLE}",
        "Generated Binary Mask",
        "Error Map",
    )
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 3, figsize=(9, 4.55), layout="constrained")
        for index, (ax, panel, title) in enumerate(zip(axes.flat, panels, titles)):
            if index == 5:
                ax.imshow(panel, interpolation="none")
            else:
                ax.imshow(
                    panel,
                    cmap="hot" if index == 2 else "gray",
                    vmin=0,
                    vmax=max(float(panel.max()), 1e-12) if index == 2 else 1,
                    interpolation="none",
                )
            ax.set_title(title, fontsize=10, pad=4)
            ax.set_axis_off()
        error_key = "The error map (right) shows true positives (green), false negatives (blue), and false positives (red)."
        fig.savefig(output / "figure3.pdf", dpi=200, metadata={"Subject": error_key})
        fig.savefig(output / "figure3.png", dpi=200, metadata={"Description": error_key})
        plt.close(fig)


def table2(fits):
    fields = ("precision", "recall", "f_measure")
    best = {field: max(row[field] for row in fits.values()) for field in fields}
    lines = [
        r"\begin{tabular}{lccccr}",
        r"\hline",
        r"Method & Rank & Precision & Recall & F-measure & Fit time (s) \\",
        r"\hline",
    ]
    for method, row in fits.items():
        rank = str(row["rank"])
        if method == "RANSAC+":
            rank = rf"$\hat r={row['coarse_rank']},\ \tilde r={row['rank']}$"
        entries = [f"{row[k]:.4f}" for k in fields]
        for i, field in enumerate(fields):
            if row[field] == best[field]:
                entries[i] = r"\textbf{" + entries[i] + "}"
        entries.append(f"{row['fit_seconds']:.2f}")
        lines.append(" & ".join([method, rank, *entries]) + r" \\")
    return "\n".join([*lines, r"\hline", r"\end{tabular}", ""])


def save_results(output, shape, noise, seed, fits, window, frames, counts, panels):
    ambient, n = shape
    if counts.shape != (len(frames), len(METHODS), 4) or panels is None:
        raise ValueError("Missing sequence counts or the RANSAC+ example frame.")
    foreground = counts[:, :, 0] + counts[:, :, 2]
    background = counts[:, :, 1] + counts[:, :, 3]
    if (
        np.any(counts < 0)
        or np.any(foreground != foreground[:, :1])
        or np.any(background != background[:, :1])
    ):
        raise ValueError("The methods must be scored on identical labeled pixels in each frame.")
    example_offset = int(np.flatnonzero(frames == EXAMPLE)[0])
    compared = {}
    for i, method in enumerate(METHODS):
        compared[method] = {
            **fits[method],
            **scores(counts[:, i].sum(axis=0)),
            f"frame_{EXAMPLE}": scores(counts[example_offset, i]),
        }
    protocol = {
        "source": URL,
        "official_zip_sha256": SHA256,
        "fit_frames_inclusive": [1, n],
        "native_width": WIDTH,
        "native_height": HEIGHT,
        "temporal_roi_inclusive": list(window),
        "score_frames_inclusive": [int(frames[0]), int(frames[-1])],
        "score_frame_count": len(frames),
        "score_frame_selection": "labeled",
        "figure_frame_id": EXAMPLE,
        "frames_with_foreground": int(np.count_nonzero(foreground[:, 0])),
        "background_only_frames": int(np.count_nonzero(foreground[:, 0] == 0)),
        "scored_foreground_pixels": int(foreground[:, 0].sum()),
        "scored_background_pixels": int(background[:, 0].sum()),
        "data": PREPROCESSING,
        "scoring": "Pool pixel counts in the spatial ROI. Foreground=255 and background=0. Ignore 50, 85, 170.",
        "binarization": f"All methods threshold absolute residuals at {MAD_MULTIPLIER} * {MAD_SCALE} * framewise MAD "
        f"and apply a {OPENING_SIZE}x{OPENING_SIZE} square opening.",
        "calibration": {
            "frame_ids": CALIBRATION_FRAMES.tolist(),
            "seed": SEED,
            "criterion": "Pooled RANSAC+ F-measure. Select C and C' first, then the shared detector.",
            "frames_in_score": int(np.isin(frames, CALIBRATION_FRAMES).sum()),
        },
        "noise": {
            "model": f"Diagonal covariance from per-pixel temporal MAD on {min(n, NOISE_FRAMES)} uniformly sampled frames",
            "seed": seed,
            "trace": noise[0],
            "operator_norm": noise[1],
        },
        "ransac_plus": {
            "epsilon_bound": EPSILON,
            "coarse_constant": COARSE_CONSTANT,
            "delta": DELTA,
            "batch_multiplier": BATCH_MULTIPLIER,
            "trial_cap": DRAW_CAP,
            "fine_threshold": "Algorithm 4.2",
            "validate_candidates": False,
        },
        "baselines": baseline_protocol(ambient),
        "timing": TIMING_SCOPE,
    }
    output.mkdir(parents=True, exist_ok=True)
    environment = {
        **numerical_environment(),
        "pillow": version("Pillow"),
        "matplotlib": version("matplotlib"),
    }
    report = {"protocol": protocol, "environment": environment, "methods": compared}
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        np.savez_compressed(
            staging / "table2_counts.npz",
            frame_ids=frames,
            methods=np.array(METHODS),
            count_order=np.array(["TP", "FP", "FN", "TN"]),
            counts=counts,
        )
        (staging / "table2.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (staging / "table2.tex").write_text(table2(compared))
        figure3(panels, staging)
        for artifact in staging.iterdir():
            artifact.replace(output / artifact.name)
    for method, row in compared.items():
        print(
            f"{method:8} rank {row['rank']:2}   precision {row['precision']:.4f}"
            f"   recall {row['recall']:.4f}   F-measure {row['f_measure']:.4f}"
            f"   fit {row['fit_seconds']:.2f} s",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=DATA, help="extracted snowFall sequence directory")
    parser.add_argument("--output-dir", type=Path, default=REPRODUCED)
    parser.add_argument(
        "--download", action="store_true", help="fetch the verified official release if missing"
    )
    args = parser.parse_args()
    if args.download:
        fetch(args.data_dir)
    if not (args.data_dir / "temporalROI.txt").is_file():
        parser.error("The CDnet sequence is missing. Pass --download or specify --data-dir.")
    with TemporaryDirectory(prefix="ransac-section5-") as temp:
        work = Path(temp)
        print(f"Reading {FRAMES} full-resolution frames.", flush=True)
        pixels = load_frames(args.data_dir, work)
        coords = frame_coordinates(pixels)
        noise = pixel_noise(pixels, SEED)
        bases, fits = {}, {}
        for name in METHODS:
            print(f"Fitting {name}.", flush=True)
            bases[name], fits[name] = fit_method(name, pixels, coords, noise, SEED)
        window, frames, counts, panels = evaluate(pixels, bases, args.data_dir)
        save_results(args.output_dir, pixels.shape, noise, SEED, fits, window, frames, counts, panels)


if __name__ == "__main__":
    main()
