import unittest

import numpy as np

from cvdpal import color, gray


def brute_force_gray(rgb):
    """Closest grey by evaluating CIEDE2000 against all 256 greys."""
    greys = np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(256, 3)
    glab = color.srgb_to_lab(greys)
    lab = color.srgb_to_lab(rgb)
    de = color.delta_e_2000(lab[:, None, :], glab[None, :, :])
    return np.argmin(de, axis=1).astype(np.uint8)


class TestGray(unittest.TestCase):
    def test_greys_map_to_themselves(self):
        greys = np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(256, 3)
        np.testing.assert_array_equal(gray.srgb_to_gray(greys), np.arange(256))

    def test_matches_brute_force(self):
        rng = np.random.default_rng(2)
        rgb = rng.integers(0, 256, (20000, 3), dtype=np.uint8)
        np.testing.assert_array_equal(gray.srgb_to_gray(rgb), brute_force_gray(rgb))

    def test_matches_brute_force_near_boundaries(self):
        # colours whose lightness sits closest to an interval boundary
        rng = np.random.default_rng(3)
        rgb = rng.integers(0, 256, (400000, 3), dtype=np.uint8)
        L = color.y_to_lightness(color.relative_luminance(rgb))
        th = gray.lightness_thresholds()
        dist = np.min(np.abs(L[:, None] - th[None, :]), axis=1)
        hard = rgb[np.argsort(dist)[:5000]]
        np.testing.assert_array_equal(gray.srgb_to_gray(hard), brute_force_gray(hard))

    def test_monotone_in_each_channel(self):
        rng = np.random.default_rng(4)
        rgb = rng.integers(0, 255, (50000, 3), dtype=np.uint8)
        g0 = gray.srgb_to_gray(rgb)
        for ch in range(3):
            brighter = rgb.copy()
            brighter[:, ch] += 1
            self.assertTrue(np.all(gray.srgb_to_gray(brighter) >= g0))

    def test_rounded_luminance_within_one_level(self):
        rng = np.random.default_rng(5)
        rgb = rng.integers(0, 256, (100000, 3), dtype=np.uint8)
        diff = gray.srgb_to_gray(rgb).astype(int) - gray.srgb_to_gray_rounded_luminance(rgb)
        self.assertLessEqual(np.abs(diff).max(), 1)


if __name__ == "__main__":
    unittest.main()
