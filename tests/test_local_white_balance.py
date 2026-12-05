import unittest

import numpy as np

from algorithms.local_white_balance import LINEAR_LUMA, _encode, _linearize, local_white_balance


class LocalWhiteBalanceTests(unittest.TestCase):
    def setUp(self):
        gray = np.random.default_rng(77).uniform(0.04, 0.40, (64, 160, 1)).astype(np.float32)
        linear = np.repeat(gray, 3, axis=-1)
        linear[:, :80] *= np.array((1.7, 1.0, 0.65), dtype=np.float32)
        linear[:, 80:] *= np.array((0.65, 1.0, 1.7), dtype=np.float32)
        self.observed = _encode(linear)

    def test_distinct_warm_and_cool_casts_and_constant_luminance(self):
        balanced, maps = local_white_balance(self.observed, self.observed, 1)
        for region in (np.s_[:, 10:45], np.s_[:, 115:150]):
            with self.subTest(region=region):
                before = np.ptp(self.observed[region], axis=-1).mean()
                after = np.ptp(balanced[region], axis=-1).mean()
                self.assertLess(after, before * 0.2)
        self.assertEqual(balanced.dtype, np.float32)
        np.testing.assert_allclose(_linearize(balanced) @ LINEAR_LUMA,
                                   _linearize(self.observed) @ LINEAR_LUMA, rtol=0, atol=2e-7)
        self.assertTrue(np.all((maps["white_balance_confidence"] >= 0) & (maps["white_balance_confidence"] <= 1)))

    def test_disable_clipped_highlight_and_ambiguous_solid_color(self):
        enhanced = self.observed.copy()
        enhanced[:4, :] = (1, 0.8, 0.7)
        off, maps = local_white_balance(self.observed, enhanced, 0)
        self.assertIs(off, enhanced)
        self.assertTrue(np.all(maps["white_balance_shift"] == 0))
        balanced, maps = local_white_balance(self.observed, enhanced, 1)
        np.testing.assert_array_equal(balanced[:4, :], enhanced[:4, :])
        solid = np.broadcast_to(np.array((0.55, 0.12, 0.08), np.float32), enhanced.shape)
        output, maps = local_white_balance(solid, solid, 1)
        np.testing.assert_array_equal(output, solid)
        self.assertTrue(np.all(maps["white_balance_confidence"] == 0))


if __name__ == "__main__":
    unittest.main()
