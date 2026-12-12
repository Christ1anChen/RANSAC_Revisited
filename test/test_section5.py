"""Numerical checks for native-pixel fitting and CDnet evaluation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

import section5 as video
from src.competitors import RPCA, STE
from src.ransac_plus import RANSAC_PLUS


class Section5Test(unittest.TestCase):
    def test_temporal_mad_uses_diagonal_covariance(self):
        pixels = np.array([[20, 25, 30, 35, 40], [0, 10, 20, 30, 40], [5, 5, 5, 5, 5]], dtype=np.uint8)
        trace, op = video.pixel_noise(pixels, seed=7)
        variances = (1.4826 * np.array([5, 10, 0]) / 255) ** 2
        self.assertAlmostEqual(trace, variances.sum())
        self.assertAlmostEqual(op, variances.max())

    def test_ste_in_frame_coordinates_matches_native_projector(self):
        rng = np.random.default_rng(17)
        pixels = rng.integers(0, 256, (72, 22), dtype=np.uint8)
        native = pixels.astype(float) / 255
        coords = video.frame_coordinates(pixels)
        np.testing.assert_allclose(coords.T @ coords, native.T @ native, atol=1e-12)
        direct, _ = STE(native, 3, seed=9)
        reduced, _ = STE(coords, 3, ambient_dimension=len(native), seed=9)
        lifted = video.lift_basis(pixels, coords, reduced)
        np.testing.assert_allclose(lifted @ lifted.T, direct @ direct.T, atol=1e-9)

    def test_altproj_sparse_gram_matches_native_updates(self):
        rng = np.random.default_rng(54)
        base = rng.uniform(60, 165, (180, 1))
        motion = rng.uniform(-15, 15, (180, 2)) @ rng.uniform(-1, 1, (2, 33))
        pixels = np.rint(base + motion).astype(np.uint8)
        pixels[31:48, 10:17] += 60
        normalized = pixels.astype(float) / 255
        gram = normalized.T @ normalized * 255**2
        for iterations in (1, 3, 20):
            direct, _ = RPCA(normalized, 3, T_max=iterations, seed=6)
            video_fit, _ = RPCA(pixels, 3, T_max=iterations, seed=6, sample_gram=gram)
            np.testing.assert_allclose(video_fit @ video_fit.T, direct @ direct.T, atol=1e-9)

    def test_ransac_plus_in_frame_coordinates_matches_native_fit(self):
        rng = np.random.default_rng(253)
        background = rng.normal(120, 10, (112, 1))
        lighting = rng.normal(0, 9, (112, 2)) @ rng.uniform(-1, 1, (2, 46))
        pixels = np.rint(background + lighting + rng.normal(size=(112, 46))).astype(np.uint8)
        native = pixels.astype(float) / 255
        coords = video.frame_coordinates(pixels)

        def budget(q):
            return min(2 * q, native.shape[1]), 40

        opts = dict(
            eps=0.1, noise_trace=112 / 255**2, noise_op_norm=1 / 255**2, C=2.0, seed=29, sampling_plan=budget
        )
        direct, rank, _ = RANSAC_PLUS(native, **opts)
        reduced, estimated_rank, _ = RANSAC_PLUS(coords, **opts)
        self.assertEqual(estimated_rank, rank)
        lifted = video.lift_basis(pixels, coords, reduced)
        np.testing.assert_allclose(lifted @ lifted.T, direct @ direct.T, atol=1e-9)

    def test_calibrated_detector_rejects_low_contrast_and_small_regions(self):
        magnitude = np.tile(np.arange(4.0), (40, 10))  # The framewise MAD stays at one.
        magnitude[2:10, 2:10] = 8.0  # Between five and six Gaussian-scaled MADs.
        magnitude[14:19, 2:7] = 10.0  # A 5 x 5 patch is removed by the opening.
        magnitude[24:31, 2:9] = 10.0
        expected = np.zeros_like(magnitude, dtype=bool)
        expected[24:31, 2:9] = True
        np.testing.assert_array_equal(video.foreground_mask(magnitude), expected)

    def test_frame_ids_ignored_labels_roi_and_border_opening(self):
        with TemporaryDirectory() as temp, patch.multiple(video, WIDTH=12, HEIGHT=10):
            folder = Path(temp)
            (folder / "groundtruth").mkdir()
            shape = (10, 12)
            roi = np.full(shape, 255, dtype=np.uint8)
            roi[0, 0] = 0
            Image.fromarray(roi).save(folder / "ROI.bmp")
            pixels = np.zeros((120, 900), dtype=np.uint8)
            fg = np.zeros(shape, dtype=bool)
            fg[:7, :8] = True
            pixels[fg.ravel(), 899] = 255
            gt = np.where(fg, 255, 0).astype(np.uint8)
            gt[0, 1:4] = [50, 85, 170]
            gt[1, 1] = 0
            gt[8, 9] = 255
            Image.fromarray(np.zeros_like(gt)).save(folder / "groundtruth/gt000898.png")
            ignored = np.full_like(gt, 170)
            ignored[0, 0] = 255  # This pixel lies outside the spatial ROI.
            Image.fromarray(ignored).save(folder / "groundtruth/gt000899.png")
            Image.fromarray(gt).save(folder / "groundtruth/gt000900.png")
            (folder / "temporalROI.txt").write_text("898 900\n")
            # Reverse insertion order to check the counts follow Table 2's method order.
            bases = {"RANSAC+": np.zeros((120, 0)), "STE": np.eye(120)}
            window, frames, counts, panels = video.evaluate(pixels, bases, folder)
            self.assertEqual(window, (898, 900))
            np.testing.assert_array_equal(frames, [898, 900])
            np.testing.assert_array_equal(counts[:, 0], [[0, 0, 0, 119], [0, 0, 52, 64]])
            np.testing.assert_array_equal(counts[:, 1], [[0, 0, 0, 119], [51, 1, 1, 63]])
            np.testing.assert_array_equal(panels[0], fg)
            square = np.ones((7, 7))
            reference = binary_dilation(binary_erosion(fg, square, border_value=1), square)
            np.testing.assert_array_equal(panels[4], reference)
            np.testing.assert_array_equal(panels[5][1, 1], [1, 0, 0])
            np.testing.assert_array_equal(panels[5][8, 9], [0, 0, 1])
            np.testing.assert_array_equal(panels[5][2, 2], [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
