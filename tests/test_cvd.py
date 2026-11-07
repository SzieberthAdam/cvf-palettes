import unittest

import numpy as np

from cvdpal import color, cvd, gray


class MachadoMatrices(unittest.TestCase):
    def test_rows_sum_to_one(self):
        # Eq. 9 of the paper: greys keep their coordinates (to six digits).
        for m in cvd.MACHADO_2009.values():
            np.testing.assert_allclose(m.sum(axis=1), 1.0, atol=2e-6)

    def test_dichromat_matrices_are_rank_two(self):
        # Protanopia and deuteranopia collapse colour space onto a plane.
        for kind in ("protanopia", "deuteranopia"):
            self.assertLess(np.linalg.svd(cvd.MACHADO_2009[kind], compute_uv=False)[-1], 1e-5)

    def test_tritan_matrix_is_not_a_dichromat(self):
        # The "tritanopia" entry is the 20 nm S-cone shift (tritanomaly);
        # the paper does not model tritanopia.  It keeps full rank.
        self.assertGreater(np.linalg.svd(cvd.MACHADO_2009["tritanopia"], compute_uv=False)[-1], 0.1)


class Simulation(unittest.TestCase):
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, (50_000, 3), dtype=np.uint8)

    def test_greys_unchanged(self):
        g = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
        for kind in cvd.MACHADO_2009:
            np.testing.assert_array_equal(cvd.simulate_srgb8(g, kind), g)
            lab = cvd.simulate_lab(g, kind)
            np.testing.assert_array_equal(lab[:, 1:], 0.0)
            np.testing.assert_allclose(lab[:, 0], gray.GRAY_LIGHTNESS, atol=1e-9)

    def test_srgb8_matches_old_pipeline_formula(self):
        # The old cvd_machado2010.py: linear -> M -> clip -> encode -> clip -> round.
        lin = color.srgb_to_linear(self.rgb)
        for kind, m in cvd.MACHADO_2009.items():
            a = np.clip(lin @ m.T, 0, 1)
            enc = np.where(a <= 0.0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - 0.055)
            ref = (np.clip(enc, 0, 1) * 255).round().astype(np.uint8)
            neutral = (self.rgb == self.rgb[:, :1]).all(axis=1)
            ref[neutral] = self.rgb[neutral]
            np.testing.assert_array_equal(cvd.simulate_srgb8(self.rgb, kind, model="machado"), ref)

    def test_lab_close_to_rounded(self):
        for kind in cvd.MACHADO_2009:
            exact = cvd.simulate_lab(self.rgb, kind, clip=True)
            rounded = color.srgb_to_lab(cvd.simulate_srgb8(self.rgb, kind))
            self.assertLess(color.delta_e_2000(exact, rounded).max(), 1.2)

    def test_clip_flag(self):
        for kind in cvd.MACHADO_2009:
            lin = cvd.simulate_linear(self.rgb, kind, clip=True)
            self.assertTrue(((lin >= 0) & (lin <= 1)).all())
            raw = cvd.simulate_linear(self.rgb, kind, clip=False)
            inside = ((raw >= 0) & (raw <= 1)).all(axis=1)
            np.testing.assert_array_equal(lin[inside], raw[inside])
            self.assertTrue(np.isfinite(cvd.simulate_lab(self.rgb, kind, clip=False)).all())

    def test_defaults(self):
        self.assertEqual(cvd.DEFAULT_MODEL["tritanopia"], "brettel")
        for kind, model in cvd.DEFAULT_MODEL.items():
            np.testing.assert_array_equal(
                cvd.vision_lab(self.rgb, kind),
                cvd.simulate_lab(self.rgb, kind, clip=False, model=model))

    def test_vision_lab(self):
        np.testing.assert_array_equal(cvd.vision_lab(self.rgb, "normal"), color.srgb_to_lab(self.rgb))
        ach = cvd.vision_lab(self.rgb, "achromatopsia")
        np.testing.assert_array_equal(ach[:, 0], gray.GRAY_LIGHTNESS[gray.srgb_to_gray(self.rgb)])
        np.testing.assert_array_equal(ach[:, 1:], 0.0)
        for v in cvd.VISIONS:
            self.assertEqual(cvd.vision_lab(self.rgb[:5], v).shape, (5, 3))


class Brettel(unittest.TestCase):
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 256, (50_000, 3), dtype=np.uint8)
    KINDS = ("protanopia", "deuteranopia", "tritanopia")

    def test_greys_unchanged(self):
        g = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
        for kind in self.KINDS:
            np.testing.assert_array_equal(cvd.simulate_srgb8(g, kind, model="brettel"), g)
            mats, _ = cvd._brettel_params(kind)
            for m in mats:
                np.testing.assert_allclose(m @ np.ones(3), 1.0, atol=1e-12)

    def test_projection(self):
        for kind in self.KINDS:
            mats, _ = cvd._brettel_params(kind)
            for m in mats:
                self.assertLess(np.linalg.svd(m, compute_uv=False)[-1], 1e-12)  # rank 2
                np.testing.assert_allclose(m @ m, m, atol=1e-12)  # idempotent

    def test_anchors_fixed(self):
        T = cvd.SMITH_POKORNY_XYZ_TO_LMS @ color.SRGB_TO_XYZ
        for kind in self.KINDS:
            mats, _ = cvd._brettel_params(kind)
            for m, wl in zip(mats, cvd._BRETTEL_SETUP[kind][1]):
                lin = np.linalg.solve(T, cvd.SMITH_POKORNY_XYZ_TO_LMS @ np.array(cvd._JUDD_VOS_XYZ[wl]))
                np.testing.assert_allclose(m @ lin, lin, atol=1e-12)

    def test_continuous_across_wings(self):
        for kind in self.KINDS:
            mats, sep = cvd._brettel_params(kind)
            x = self.rng.random((1000, 3))
            x -= np.outer(x @ sep, sep) / (sep @ sep)
            np.testing.assert_allclose(x @ mats[0].T, x @ mats[1].T, atol=1e-12)

    def test_close_to_machado_for_red_green(self):
        # Machado et al. report their dichromat model as equivalent to Brettel's.
        for kind in ("protanopia", "deuteranopia"):
            d = color.delta_e_2000(cvd.simulate_lab(self.rgb, kind, clip=True, model="machado"),
                                   cvd.simulate_lab(self.rgb, kind, clip=True, model="brettel"))
            self.assertLess(np.median(d), 3.0)


if __name__ == "__main__":
    unittest.main()
