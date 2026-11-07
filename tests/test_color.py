import unittest

import numpy as np

from cvdpal import color

# Sharma, Wu & Dalal (2005), supplementary test data: L1 a1 b1 L2 a2 b2 dE00
SHARMA = np.array([
    [50.0000, 2.6772, -79.7751, 50.0000, 0.0000, -82.7485, 2.0425],
    [50.0000, 3.1571, -77.2803, 50.0000, 0.0000, -82.7485, 2.8615],
    [50.0000, 2.8361, -74.0200, 50.0000, 0.0000, -82.7485, 3.4412],
    [50.0000, -1.3802, -84.2814, 50.0000, 0.0000, -82.7485, 1.0000],
    [50.0000, -1.1848, -84.8006, 50.0000, 0.0000, -82.7485, 1.0000],
    [50.0000, -0.9009, -85.5211, 50.0000, 0.0000, -82.7485, 1.0000],
    [50.0000, 0.0000, 0.0000, 50.0000, -1.0000, 2.0000, 2.3669],
    [50.0000, -1.0000, 2.0000, 50.0000, 0.0000, 0.0000, 2.3669],
    [50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0009, 7.1792],
    [50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0010, 7.1792],
    [50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0011, 7.2195],
    [50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0012, 7.2195],
    [50.0000, -0.0010, 2.4900, 50.0000, 0.0009, -2.4900, 4.8045],
    [50.0000, -0.0010, 2.4900, 50.0000, 0.0010, -2.4900, 4.8045],
    [50.0000, -0.0010, 2.4900, 50.0000, 0.0011, -2.4900, 4.7461],
    [50.0000, 2.5000, 0.0000, 50.0000, 0.0000, -2.5000, 4.3065],
    [50.0000, 2.5000, 0.0000, 73.0000, 25.0000, -18.0000, 27.1492],
    [50.0000, 2.5000, 0.0000, 61.0000, -5.0000, 29.0000, 22.8977],
    [50.0000, 2.5000, 0.0000, 56.0000, -27.0000, -3.0000, 31.9030],
    [50.0000, 2.5000, 0.0000, 58.0000, 24.0000, 15.0000, 19.4535],
    [50.0000, 2.5000, 0.0000, 50.0000, 3.1736, 0.5854, 1.0000],
    [50.0000, 2.5000, 0.0000, 50.0000, 3.2972, 0.0000, 1.0000],
    [50.0000, 2.5000, 0.0000, 50.0000, 1.8634, 0.5757, 1.0000],
    [50.0000, 2.5000, 0.0000, 50.0000, 3.2592, 0.3350, 1.0000],
    [60.2574, -34.0099, 36.2677, 60.4626, -34.1751, 39.4387, 1.2644],
    [63.0109, -31.0961, -5.8663, 62.8187, -29.7946, -4.0864, 1.2630],
    [61.2901, 3.7196, -5.3901, 61.4292, 2.2480, -4.9620, 1.8731],
    [35.0831, -44.1164, 3.7933, 35.0232, -40.0716, 1.5901, 1.8645],
    [22.7233, 20.0904, -46.6940, 23.0331, 14.9730, -42.5619, 2.0373],
    [36.4612, 47.8580, 18.3852, 36.2715, 50.5065, 21.2231, 1.4146],
    [90.8027, -2.0831, 1.4410, 91.1528, -1.6435, 0.0447, 1.4441],
    [90.9257, -0.5406, -0.9208, 88.6381, -0.8985, -0.7239, 1.5381],
    [6.7747, -0.2908, -2.4247, 5.8714, -0.0985, -2.2286, 0.6377],
    [2.0776, 0.0795, -1.1350, 0.9033, -0.0636, -0.5514, 0.9082],
])


class TestDeltaE2000(unittest.TestCase):
    def test_sharma_reference_pairs(self):
        de = color.delta_e_2000(SHARMA[:, 0:3], SHARMA[:, 3:6])
        np.testing.assert_allclose(de, SHARMA[:, 6], atol=5e-5)

    def test_symmetric(self):
        np.testing.assert_allclose(color.delta_e_2000(SHARMA[:, 3:6], SHARMA[:, 0:3]),
                                   SHARMA[:, 6], atol=5e-5)

    def test_float32_close_to_float64(self):
        # Pairs 9-15 probe the hue discontinuity at 180 degrees with b* of
        # about 1e-3; float32 cannot resolve that, so they are left out here.
        rows = np.r_[0:8, 15:34]
        de32 = color.delta_e_2000(SHARMA[rows, 0:3].astype(np.float32),
                                  SHARMA[rows, 3:6].astype(np.float32))
        self.assertEqual(de32.dtype, np.float32)
        np.testing.assert_allclose(de32, SHARMA[rows, 6], atol=2e-3)

    def test_neutral_sensitivity_is_avoided(self):
        # grey vs chromatic colour: depends on L* only plus a constant
        lab = color.srgb_to_lab(np.array([[35, 68, 134], [70, 70, 70], [71, 71, 71]], np.uint8))
        self.assertEqual(lab[1, 1], 0.0)
        self.assertEqual(lab[1, 2], 0.0)
        d70, d71 = color.delta_e_2000(lab[0], lab[1:])
        self.assertLess(d71, d70)

    def test_black_white_is_100(self):
        lab = color.srgb_to_lab(np.array([[0, 0, 0], [255, 255, 255]], np.uint8))
        self.assertAlmostEqual(float(color.delta_e_2000(lab[0], lab[1])), 100.0, places=5)


class TestConversions(unittest.TestCase):
    def test_greys_are_neutral(self):
        greys = np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(256, 3)
        lab = color.srgb_to_lab(greys)
        np.testing.assert_allclose(lab[:, 1:], 0.0, atol=1e-12)
        self.assertTrue(np.all(np.diff(lab[:, 0]) > 0))

    def test_white_point(self):
        np.testing.assert_allclose(color.WHITE_XYZ, [0.95045593, 1.0, 1.08905775], atol=1e-7)
        np.testing.assert_allclose(color.SRGB_TO_XYZ[1], [0.21263901, 0.71516868, 0.07219232], atol=1e-7)

    def test_known_lab_values(self):
        # Commonly quoted values use the rounded IEC matrix and a separately
        # rounded white point; they agree with ours to about 0.01.
        lab = color.srgb_to_lab(np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8))
        np.testing.assert_allclose(lab, [[53.2408, 80.0925, 67.2032],
                                         [87.7347, -86.1827, 83.1793],
                                         [32.2970, 79.1875, -107.8602]], atol=1e-2)

    def test_integer_and_float_input_agree(self):
        rgb = np.random.default_rng(1).integers(0, 256, (1000, 3), dtype=np.uint8)
        np.testing.assert_allclose(color.srgb_to_lab(rgb), color.srgb_to_lab(rgb / 255.0), atol=1e-10)

    def test_linear_roundtrip(self):
        v = np.arange(256, dtype=np.uint8)
        back = color.linear_to_srgb(color.srgb_to_linear(v)) * 255
        np.testing.assert_allclose(back, v, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
