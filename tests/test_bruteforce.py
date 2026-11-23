import itertools
import os
import tempfile
import time
import unittest

import numpy as np

from cvdpal import bruteforce as bf

VISIONS = ("normal", "deuteranopia", "tritanopia", "achromatopsia")


def _qualities(labs_pal):
    return bf.palette_key(labs_pal)[:, 0]


class Subset(unittest.TestCase):
    rng = np.random.default_rng(5)
    colors = rng.integers(0, 256, (30, 3), dtype=np.uint8)

    def reference(self, n, ratio, visions=VISIONS):
        labs = bf.vision_labs(self.colors, visions)
        combos = np.array(list(itertools.combinations(range(len(self.colors)), n)))
        keys = bf.palette_key(labs[:, combos].transpose(1, 0, 2, 3))
        q = keys[:, 0]
        ok = q >= ratio * q.max()
        order = np.lexsort(keys[ok].T[::-1])[::-1]
        return [tuple(c) for c in combos[ok][order]]

    def test_matches_exhaustive(self):
        for n, ratio in ((2, 1.0), (4, 1.0), (4, 0.9), (5, 0.85)):
            res = bf.search_subset(self.colors, n, VISIONS, ratio=ratio, workers=1)
            self.assertEqual([r.indices for r in res], self.reference(n, ratio))

    def test_vision_selection(self):
        v = ("normal", "protanopia")
        res = bf.search_subset(self.colors, 4, v, ratio=0.95, workers=1)
        self.assertEqual([r.indices for r in res], self.reference(4, 0.95, v))
        self.assertEqual(set(res[0].vision_minima), set(v))
        self.assertAlmostEqual(res[0].minimum, min(res[0].vision_minima.values()), places=9)

    def test_floor(self):
        res = bf.search_subset(self.colors, 4, VISIONS, ratio=0.0, floor=10.0, workers=1)
        q = [r.minimum for r in res]
        self.assertTrue(all(x >= 10.0 for x in q))
        ref = self.reference(4, 0.0)
        labs = bf.vision_labs(self.colors, VISIONS)
        allq = _qualities(labs[:, np.array(ref)].transpose(1, 0, 2, 3))
        self.assertEqual(len(res), int((allq >= 10.0).sum()))

    def test_parallel_and_checkpoint(self):
        import os  # noqa: PLC0415
        import tempfile  # noqa: PLC0415

        ref = self.reference(4, 0.9)
        with tempfile.TemporaryDirectory() as d:
            ck = os.path.join(d, "ck.pickle")
            res = bf.search_subset(self.colors, 4, VISIONS, ratio=0.9, workers=2, checkpoint=ck)
            self.assertEqual([r.indices for r in res], ref)
            # A finished checkpoint is reused without searching again.
            res2 = bf.search_subset(self.colors, 4, VISIONS, ratio=0.9, workers=1, checkpoint=ck)
            self.assertEqual([r.indices for r in res2], ref)


_RNG = np.random.default_rng(9)
_LISTS = ([np.zeros((1, 3), np.uint8)]
          + [_RNG.integers(0, 256, (k, 3), dtype=np.uint8) for k in (9, 6, 11)]
          + [np.full((1, 3), 255, np.uint8)])


class Product(unittest.TestCase):
    lists = _LISTS

    def reference(self, ratio, visions=VISIONS):
        labs = [bf.vision_labs(c, visions) for c in self.lists]
        prods = np.array(list(itertools.product(*[range(len(c)) for c in self.lists])))
        L = np.stack([labs[k][:, prods[:, k]] for k in range(len(self.lists))], axis=2)
        keys = bf.palette_key(L.transpose(1, 0, 2, 3))
        q = keys[:, 0]
        ok = q >= ratio * q.max()
        order = np.lexsort(keys[ok].T[::-1])[::-1]
        return [tuple(c) for c in prods[ok][order]]

    def test_matches_exhaustive(self):
        for ratio in (1.0, 0.9, 0.7):
            res = bf.search_product(self.lists, VISIONS, ratio=ratio, workers=1)
            self.assertEqual([r.indices for r in res], self.reference(ratio))

    def test_colours_in_list_order(self):
        res = bf.search_product(self.lists, VISIONS, workers=1)
        for k, c in enumerate(res[0].colors):
            np.testing.assert_array_equal(c, self.lists[k][res[0].indices[k]])

    def test_parallel(self):
        res = bf.search_product(self.lists, ("normal", "deuteranopia"), ratio=0.8, workers=2)
        self.assertEqual([r.indices for r in res], self.reference(0.8, ("normal", "deuteranopia")))

    def test_deadline(self):
        # Past the deadline nothing is searched; the checkpoint keeps every
        # branch for the next run, which finishes the search.
        with tempfile.TemporaryDirectory() as d:
            ck = os.path.join(d, "ck.pkl")
            res = bf.search_product(self.lists, VISIONS, workers=1, checkpoint=ck, deadline=time.time() - 1)
            self.assertEqual(res, [])
            res = bf.search_product(self.lists, VISIONS, workers=1, checkpoint=ck, deadline=time.time() + 600)
            self.assertEqual([r.indices for r in res], self.reference(1.0))


class Visions(unittest.TestCase):
    def test_letter_codes(self):
        self.assertEqual(bf.parse_visions("pda"), ("protanopia", "deuteranopia", "achromatopsia"))
        self.assertEqual(bf.parse_visions(["an", "tritanopia"]),
                         ("normal", "tritanopia", "achromatopsia"))
        self.assertEqual(bf.parse_visions("npdta"), bf.cvd.VISIONS)
        with self.assertRaises(ValueError):
            bf.parse_visions("px")

    def test_search_accepts_codes(self):
        res = bf.search_subset(Subset.colors, 3, "na", workers=1)
        self.assertEqual(set(res[0].vision_minima), {"normal", "achromatopsia"})


class Limits(unittest.TestCase):
    def test_branch_sizes(self):
        import math  # noqa: PLC0415

        for m, n in ((30, 4), (216, 6), (12, 12), (1000, 3)):
            tasks, weights = bf._subset_tasks(m, n)
            self.assertEqual(sum(weights), math.comb(m, n))
            self.assertEqual(len(set(tasks)), len(tasks))

    def test_too_many_results(self):
        # More palettes than max_results qualify: the search keeps its memory
        # bounded and ends with an error instead of a truncated answer.
        for w in (1, 2):
            with self.assertRaises(OverflowError):
                bf.search_subset(Subset.colors, 4, VISIONS, ratio=0.0, workers=w, max_results=50)

    def test_results_exactly_at_limit(self):
        ref = Subset().reference(4, 0.7)
        res = bf.search_subset(Subset.colors, 4, VISIONS, ratio=0.7, workers=1, max_results=len(ref))
        self.assertEqual([r.indices for r in res], ref)

    def test_memory_check(self):
        old = bf._available_memory
        bf._available_memory = lambda: 1 << 20
        try:
            with self.assertRaises(MemoryError):
                bf.search_subset(Subset.colors, 3, workers=1)
        finally:
            bf._available_memory = old

    def test_progress_callback(self):
        seen = []
        bf.search_subset(Subset.colors, 4, VISIONS, workers=1, progress=seen.append)
        self.assertTrue(seen)
        last = seen[-1]
        self.assertEqual(last.done, last.total)
        self.assertAlmostEqual(last.fraction, 1.0)
        self.assertEqual(last.remaining, 0.0)
        self.assertIn("100.0%", bf.format_progress(last))


class Report(unittest.TestCase):
    def test_layout_and_markers(self):
        cols = Subset.colors[:5]
        rep = bf.report(cols, "pd", rank=3).splitlines()
        self.assertIn("[ 3 ]", rep[0])
        self.assertIn("protanopia", rep[0])
        self.assertIn("(normal)", rep[0])
        self.assertEqual(sum(1 for line in rep if " vs. " in line), 10)
        res = bf.search_subset(cols, 5, "pd", workers=1)[0]
        lowest = [line for line in rep if line.lstrip().startswith("pairs")][0]
        self.assertIn(f"{res.minimum:.6f}", lowest)
        first_pair = [line for line in rep if " vs. " in line][0]
        self.assertIn("#", first_pair)  # the weakest pair holds the overall minimum
        np.testing.assert_array_equal(bf.cvd.vision_srgb8(cols, "normal"), cols)
        g = bf.cvd.vision_srgb8(cols, "achromatopsia")
        self.assertTrue((g[:, 0] == g[:, 1]).all() and (g[:, 1] == g[:, 2]).all())


class CommandLine(unittest.TestCase):
    def test_png_palette_is_read_as_its_colours(self):
        import os  # noqa: PLC0415
        import tempfile  # noqa: PLC0415

        from cvdpal import io  # noqa: PLC0415

        cols = Subset.colors[[3, 1, 4, 1, 5]]  # a repeated colour, too
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.png")
            io.write_png(path, cols, scale=16)
            np.testing.assert_array_equal(bf._read_colors(path), cols[[0, 1, 2, 4]])

    def test_short_options(self):
        import contextlib  # noqa: PLC0415
        import io as _io  # noqa: PLC0415
        import os  # noqa: PLC0415
        import tempfile  # noqa: PLC0415

        from cvdpal import io  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as d:
            pal = os.path.join(d, "in.hex")
            io.write_hex(pal, Subset.colors[:12])
            out = os.path.join(d, "out.txt")
            with contextlib.redirect_stderr(_io.StringIO()):
                bf.main(["s", pal, "3", "-vi", "npd", "-ex", "n", "-r", "0.9", "-w", "1",
                         "-o", out, "-pd", os.path.join(d, "pals"), "-mr", "1000", "-t", "0",
                         "-sh", "nat"])
            with open(out, encoding="utf-8") as f:
                lines = f.read().splitlines()
            self.assertIn("protanop", lines[0])
            self.assertNotIn("normal", lines[0])
            # Default: the best 10, and only normal vision besides the optimised ones.
            pals2 = os.path.join(d, "pals2")
            with contextlib.redirect_stderr(_io.StringIO()):
                bf.main(["s", pal, "3", "-vi", "pd", "-r", "0.5", "-w", "1", "-o", out, "-pd", pals2])
            with open(out, encoding="utf-8") as f:
                self.assertEqual(len(f.read().splitlines()) - 1, 10)
            files = os.listdir(pals2)
            # .pal .hex .png .txt, and a subdirectory per shown deficiency
            self.assertEqual(sorted(f for f in files if "." not in f), ["deuteranopia", "protanopia"])
            self.assertEqual(len(files), 10 * 4 + 2)
            self.assertEqual(len(os.listdir(os.path.join(pals2, "protanopia"))), 10)
            self.assertTrue(os.path.exists(os.path.join(pals2, "deuteranopia", "0001.png")))
            with open(os.path.join(pals2, "0001.txt"), encoding="utf-8") as f:
                rep2 = f.read()
            self.assertIn("(normal)", rep2)
            self.assertNotIn("tritanopia", rep2)
            ref = bf.search_subset(Subset.colors[:12], 3, "pd", ratio=0.9, workers=1)
            self.assertEqual(len(lines) - 1, len(ref))
            files = os.listdir(os.path.join(d, "pals"))
            # .pal, .hex, .png, .txt, and a subdirectory per non-normal vision
            self.assertEqual(len(files), 4 * len(ref) + 4)
            for v in ("protanopia", "deuteranopia", "tritanopia", "achromatopsia"):
                self.assertTrue(os.path.exists(os.path.join(d, "pals", v, "0001.png")))
            with open(os.path.join(d, "pals", "0001.txt"), encoding="utf-8") as f:
                rep = f.read()
            self.assertIn("(normal)", rep)
            self.assertIn("(tritanopia)", rep)
            self.assertIn("(achromatopsia)", rep)
            self.assertIn(f"{ref[0].minimum:.6f}", rep)


if __name__ == "__main__":
    unittest.main()
