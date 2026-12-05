import unittest
from unittest.mock import patch

import numpy as np

from algorithms import DEFAULT_ALGORITHM, enhance, exposure_correction
from algorithms.proposed import StageCache


class LocalRelightTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(349)
        self.image = np.full((84, 130, 3), 0.053, dtype=np.float32)
        self.image[:, 65:] = 0.64
        self.image += rng.uniform(-0.007, 0.007, self.image.shape).astype(np.float32)

    def test_dark_gain_and_protected_highlights(self):
        before, maps = enhance(self.image, "unified_split_chroma")
        after, diag = enhance(self.image, "unified_local_relight", {"white_balance_strength": 0})
        shadow = np.s_[20:64, 10:30]
        normal = np.s_[20:64, 96:116]
        np.testing.assert_array_equal(diag["gain"][shadow], maps["gain"][shadow])
        np.testing.assert_array_equal(diag["relight_weight"][shadow], 1)
        self.assertGreater(float(after[shadow].mean() - self.image[shadow].mean()), 0.04)
        np.testing.assert_array_equal(diag["relight_weight"][normal], 0)
        np.testing.assert_array_equal(after[normal], self.image[normal])
        self.assertTrue(np.all(diag["gain"] <= maps["gain"]))

    def test_toggles_preserve_baseline_and_reuse_exposure_encoder(self):
        cache = StageCache(self.image)
        predictor = exposure_correction._exposure_prediction
        with patch.object(exposure_correction, "_exposure_prediction", wraps=predictor) as wrapped:
            baseline, _ = enhance(self.image, "unified_split_chroma", cache=cache)
            neutral, _ = enhance(self.image, "unified_local_relight",
                                 {"relight_strength": 0, "white_balance_strength": 0}, cache=cache)
            np.testing.assert_array_equal(neutral, baseline)
            _, relight = enhance(self.image, "unified_local_relight", {"white_balance_strength": 0}, cache=cache)
            _, joint = enhance(self.image, "unified_local_relight", {"white_balance_strength": 0.65}, cache=cache)
            np.testing.assert_array_equal(joint["gain"], relight["gain"])
            self.assertEqual(wrapped.call_count, 1)
        self.assertEqual(DEFAULT_ALGORITHM, "adaptive")


if __name__ == "__main__":
    unittest.main()
