import itertools
import unittest

import numpy as np

from cvdpal import grayscale

# GRAYSCALE palettes as published in 2021 (old repo: grayscale-palette/*.hex)
PUBLISHED = {
    2: "00 FF",
    3: "00 77 FF",
    4: "00 58 98 FF",
    5: "00 43 77 AF FF",
    6: "00 38 64 8A BC FF",
    7: "00 30 56 77 9A C7 FF",
    8: "00 2B 4C 6A 85 A6 CE FF",
    9: "00 26 43 5E 77 90 AF D3 FF",
    10: "00 23 3D 56 6D 82 9A B7 D8 FF",
    11: "00 20 38 4F 64 77 8B A2 BD DC FF",
    12: "00 1E 34 49 5D 6F 80 93 A9 C2 DF FF",
    13: "00 1C 30 43 55 66 76 86 99 AE C6 E1 FF",
    14: "00 1B 2D 3F 50 60 6F 7E 8E A0 B4 CA E3 FF",
    15: "00 19 2A 3B 4B 5A 69 77 85 95 A6 B9 CE E5 FF",
    16: "00 18 28 38 47 56 64 71 7E 8C 9B AB BD D1 E7 FF",
}
PUBLISHED_MIN = {2: 100.00, 3: 36.49, 4: 25.34, 5: 18.54, 6: 14.98, 7: 12.36, 8: 10.65,
                 9: 9.25, 10: 8.22, 11: 7.39, 12: 6.72, 13: 6.15, 14: 5.67, 15: 5.21, 16: 4.82}


def levels(s):
    return tuple(int(v, 16) for v in s.split())


class TestGrayscale(unittest.TestCase):
    def test_reproduces_published_palettes(self):
        for n, s in PUBLISHED.items():
            with self.subTest(n=n):
                self.assertEqual(grayscale.optimal_palette(n), levels(s))
                self.assertAlmostEqual(grayscale.palette_key(levels(s))[0], PUBLISHED_MIN[n], delta=0.005)

    def test_difference_grows_with_gap(self):
        d = grayscale.gray_delta_e_matrix()
        i, j = np.triu_indices(255)
        self.assertTrue(np.all(np.diff(d, axis=1)[i, j] > 0))

    def test_dp_matches_exhaustive_search(self):
        d = grayscale.gray_delta_e_matrix()
        # exhaustive over a coarse grid of levels, against the DP on the same grid
        for n in (3, 4, 5):
            best = max(min(d[a, b] for a, b in zip(p, p[1:]))
                       for mid in itertools.combinations(range(1, 255), n - 2)
                       for p in [(0, *mid, 255)])
            with self.subTest(n=n):
                self.assertAlmostEqual(best, grayscale.best_minimum(n), places=12)

    def test_all_optimal_palettes_reach_the_minimum(self):
        t = grayscale.best_minimum(16)
        sols = grayscale.optimal_palettes(16)
        self.assertEqual(len(sols), 5)
        for p in sols:
            self.assertGreaterEqual(grayscale.palette_key(p)[0], t - 1e-9)


if __name__ == "__main__":
    unittest.main()
