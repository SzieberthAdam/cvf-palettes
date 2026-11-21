import pathlib
import tempfile
import unittest

import numpy as np

from cvdpal import bruteforce as bf
from cvdpal import cvf, cvfpage, gray, opencl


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

    def test_ratio_and_spread(self):
        a = [[0, 0, 0], [0, 1, 229], [119, 119, 119], [255, 149, 24], [255, 255, 255]]
        b = [list(c) for c in a]
        b[3] = [255, 150, 24]  # same palette within 10 dE: dropped
        c = [list(x) for x in a]
        c[1] = [120, 0, 200]
        bad = [[0, 0, 0], [10, 10, 10], [20, 20, 20], [30, 30, 30], [255, 255, 255]]
        got = cvf.assortment(self.optima([a, b, c, bad]))
        got = [p.tolist() for p in got]
        self.assertEqual(got[0], a)
        self.assertNotIn(b, got)
        self.assertNotIn(bad, got)


@unittest.skipUnless(opencl.available(), "no OpenCL GPU")
class SearchTest(unittest.TestCase):
    def test_cvf04_and_page(self):
        with tempfile.TemporaryDirectory() as d:
            opt = cvf.search(4, 1, state=pathlib.Path(d) / "s.json", seed=1, log=lambda m: None)
            self.assertGreater(opt[0]["minimum"], 34)
            pals = cvf.assortment(opt)
            cvf.write_level(d, 4, pals)
            self.assertTrue((pathlib.Path(d) / "cvf04" / "cvf04-0001.txt").exists())
            self.assertTrue((pathlib.Path(d) / "cvf04" / "tritanopia" / "cvf04-0001.08x.png").exists())
            page = cvfpage.write(d).read_text(encoding="utf-8")
            self.assertIn("CVF04-1 ", page)
            self.assertIn("CVF05 │ soon", page)


if __name__ == "__main__":
    unittest.main()
