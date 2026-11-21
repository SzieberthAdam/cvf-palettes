import unittest

import numpy as np

from cvdpal import bruteforce as bf
from cvdpal import color, opencl


@unittest.skipUnless(opencl.available(), "no OpenCL GPU")
class OpenCL(unittest.TestCase):
    rng = np.random.default_rng(11)
    visions = bf.parse_visions("npdta")
    special = np.array([[0, 0, 0], [255, 255, 255], [128, 128, 128], [1, 1, 1], [254, 254, 254],
                        [255, 0, 0], [0, 255, 0], [0, 0, 255], [1, 0, 0], [0, 0, 1], [128, 128, 129]],
                       np.uint8)

    def labs(self, n):
        cols = np.concatenate([self.special, self.rng.integers(0, 256, (n, 3), dtype=np.uint8)])
        return bf.vision_labs(cols, self.visions)

    def test_table_matches_numpy(self):
        a, b = self.labs(700), self.labs(500)
        ref = bf.min_delta_e(a, b, out_dtype=np.float64)
        got = opencl.min_delta_e(a, b)
        self.assertEqual(got.dtype, np.float32)
        self.assertLess(np.abs(got - ref).max(), 1e-4)

    def test_hue_wrap(self):
        # Hue angles 180 degrees apart: CIEDE2000 jumps there, float32 alone is off by up to 14 dE.
        n = 2000
        h1 = self.rng.uniform(0, 360, n)
        h2 = (h1 + 180 + self.rng.uniform(-2e-4, 2e-4, n)) % 360
        c1, c2 = self.rng.uniform(5, 40, n), self.rng.uniform(5, 40, n)
        l1 = self.rng.uniform(20, 80, n)
        l2 = l1 + self.rng.uniform(-10, 10, n)
        lab1 = np.stack([l1, c1 * np.cos(np.radians(h1)), c1 * np.sin(np.radians(h1))], -1)
        lab2 = np.stack([l2, c2 * np.cos(np.radians(h2)), c2 * np.sin(np.radians(h2))], -1)
        ref = color.delta_e_2000(lab1, lab2)
        got = np.diagonal(opencl.min_delta_e(lab1[None], lab2[None]))
        self.assertLess(np.abs(got - ref).max(), 1e-4)

    def test_row_stats(self):
        a, b = self.labs(900), self.labs(1300)
        ref = bf.min_delta_e(a, b, out_dtype=np.float64)
        thr = 25.0
        rmax, count = opencl.row_stats(a, b, thr)
        self.assertLess(np.abs(rmax - ref.max(axis=1)).max(), 1e-4)
        # Pairs within float32 rounding of the threshold may count either way.
        sure = np.abs(ref - thr) > 1e-4
        lo = ((ref >= thr) & sure).sum(axis=1)
        hi = (ref >= thr).sum(axis=1) + (~sure).sum(axis=1)
        self.assertTrue(((lo <= count) & (count <= hi)).all())

    def test_row_best(self):
        a, b = self.labs(900), self.labs(1300)
        cap = self.rng.uniform(10, 60, b.shape[1]).astype(np.float32)
        ref = np.minimum(bf.min_delta_e(a, b, out_dtype=np.float64), cap[None])
        best, arg = opencl.row_best(a, b, cap)
        self.assertLess(np.abs(best - ref.max(axis=1)).max(), 1e-4)
        self.assertLess(np.abs(ref[np.arange(len(arg)), arg] - ref.max(axis=1)).max(), 1e-4)

    def test_resident(self):
        a, b = self.labs(300), self.labs(200)
        ra = opencl.Resident(a)
        np.testing.assert_array_equal(opencl.min_delta_e(ra, b), opencl.min_delta_e(a, b))
        rows = np.array([5, 0, 17])
        np.testing.assert_array_equal(opencl.min_delta_e(ra.take(rows), b), opencl.min_delta_e(a[:, rows], b))

    def test_bruteforce_uses_it(self):
        a, b = self.labs(1200), self.labs(1000)
        self.assertGreaterEqual(a.shape[0] * a.shape[1] * b.shape[1], bf._GPU_MIN_PAIRS)
        np.testing.assert_array_equal(bf.min_delta_e(a, b), opencl.min_delta_e(a, b))

    def test_empty(self):
        a = self.labs(5)
        self.assertEqual(opencl.min_delta_e(a, a[:, :0]).shape, (a.shape[1], 0))
        rmax, count = opencl.row_stats(a[:, :0], a, 1.0)
        self.assertEqual(rmax.shape, (0,))


if __name__ == "__main__":
    unittest.main()
