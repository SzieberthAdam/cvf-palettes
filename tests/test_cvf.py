import pathlib
import tempfile
import unittest

import numpy as np

from cvdpal import bruteforce as bf
from cvdpal import color, cvf, gray, opencl


class LevelTest(unittest.TestCase):
    def test_black_and_white_are_pure(self):
        np.testing.assert_array_equal(cvf.level_colors(0), [[0, 0, 0]])
        np.testing.assert_array_equal(cvf.level_colors(255), [[255, 255, 255]])

    def test_level_holds_its_grey(self):
        c = cvf.level_colors(0x77)
        self.assertGreater(len(c), 30000)
        self.assertTrue((gray.srgb_to_gray(c) == 0x77).all())
        self.assertIn([0x77, 0x77, 0x77], c.tolist())


class AssortmentTest(unittest.TestCase):
    def optima(self, pals):
        out = []
        for p in pals:
            labs = bf.vision_labs(np.array(p, np.uint8), cvf.VISIONS)
            out.append({"hex": ["%02x%02x%02x" % tuple(c) for c in p],
                        "minimum": float(bf.palette_key(labs[None])[0, 0])})
        return sorted(out, key=lambda s: s["minimum"], reverse=True)

    A = [[0, 0, 0], [0, 1, 229], [119, 119, 119], [255, 149, 24], [255, 255, 255]]

    def variant(self, i, c):
        q = [list(x) for x in self.A]
        q[i] = c
        return q

    def test_all_within_ratio_when_few(self):
        a = self.A
        b = self.variant(3, [255, 150, 24])  # nearly the same: still shown
        c = self.variant(1, [120, 0, 200])
        bad = [[0, 0, 0], [10, 10, 10], [20, 20, 20], [30, 30, 30], [255, 255, 255]]
        got = [p.tolist() for p in cvf.assortment(self.optima([a, b, c, bad]), at_least=1)]
        self.assertEqual(got[0], a)
        self.assertIn(b, got)
        self.assertNotIn(bad, got)
        # Too few within 90 %: the next ones below fill up.
        got = [p.tolist() for p in cvf.assortment(self.optima([a, b, c, bad]), at_least=4)]
        self.assertIn(bad, got)

    def test_most_different_when_many(self):
        a = self.A
        near = self.variant(3, [255, 150, 24])
        far1 = self.variant(1, [120, 0, 200])
        far2 = self.variant(3, [0, 200, 255])
        opt = self.optima([a, near, far1, far2])
        got = [p.tolist() for p in cvf.assortment(opt, ratio=0, limit=3)]
        self.assertEqual(len(got), 3)
        self.assertIn(a, got)  # the winner always
        self.assertNotIn(near, got)
        self.assertEqual([p.tolist() for p in cvf.assortment(opt, ratio=0, limit=1)], [a])


@unittest.skipUnless(opencl.available(), "no OpenCL GPU")
class SearchTest(unittest.TestCase):
    def test_cvf04(self):
        with tempfile.TemporaryDirectory() as d:
            opt = cvf.search(4, 1, state=pathlib.Path(d) / "s.json", seed=1, log=lambda m: None)
            self.assertGreater(opt[0]["minimum"], 34)
            pals = cvf.assortment(opt)
            cvf.write_level(d, 4, pals)
            self.assertTrue((pathlib.Path(d) / "cvf04" / "cvf04.01.txt").exists())
            self.assertTrue((pathlib.Path(d) / "cvf04" / "cvf04.01.png").exists())
            self.assertFalse((pathlib.Path(d) / "cvf04" / "tritanopia").exists())


@unittest.skipUnless(opencl.available(), "no OpenCL GPU")
class RefineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = cvf.Problem(4)

    def test_cover(self):
        p, k = self.p, self.p.free[0]
        reps, rad = p.cover(k, 5, 64, radius=8.0)
        self.assertEqual(reps[0], 5)
        lab = p._normal(k)
        d = np.min([normal_de(lab, lab[r]) for r in reps], axis=0)
        self.assertAlmostEqual(float(d.max()), rad, places=4)
        self.assertTrue(rad <= 8.0 or len(reps) == 64)
        near, _ = p.cover(k, 5, 64, radius=2.0, within=6.0)
        self.assertTrue((normal_de(lab[near], lab[5]) <= 6.0).all())

    def test_refine_returns_to_the_optimum(self):
        # CVF04 pair moves are exact: 35.4494.  The fine check keeps the
        # optimum, and brings a palette moved 3-4 dE away from it back.
        p = self.p
        opt, key = p.descend((0, 0, 0, 0))
        self.assertAlmostEqual(key[0], 35.4494, places=3)
        sel, k2, found = p.refine(opt, key)
        self.assertEqual(k2, key)
        self.assertEqual(found, [])
        k = p.free[0]
        lab = p._normal(k)
        d = normal_de(lab, lab[opt[k]])
        moved = list(opt)
        moved[k] = int(np.flatnonzero((d > 3) & (d < 4))[0])
        moved = tuple(moved)
        self.assertLess(p.key(moved)[0], key[0])
        sel, k3, found = p.refine(moved, p.key(moved))
        self.assertAlmostEqual(k3[0], key[0], places=4)
        self.assertTrue(found)


def normal_de(lab, ref):
    return color.delta_e_2000(lab, ref[None])


if __name__ == "__main__":
    unittest.main()

    def test_exhaust_finds_cvf04_optimum(self):
        # The proven CVF04 optimum: its row colour leads to its partner.
        p = cvf.Problem(4)
        _, rows, cols = p.bf_plan()
        r = int(np.flatnonzero((p.colors[rows] == [0xE3, 0x7E, 0x00]).all(axis=1))[0])
        res = p.exhaust([r], 35.0, 0.9)
        self.assertEqual(len(res), 1)
        sel, q = res[0]
        self.assertEqual(p.colors[cols][sel[cols]].tolist(), [0x00, 0x36, 0xFF])
        self.assertAlmostEqual(q, 35.4494, places=3)
