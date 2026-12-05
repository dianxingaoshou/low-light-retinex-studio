import unittest
from unittest.mock import patch

import numpy as np

from algorithms import DEFAULT_ALGORITHM, enhance
from algorithms import exposure_correction
from algorithms.color import rgb_to_gray
from algorithms.proposed import StageCache


class RegionalDenoiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(37)
        cls.image = rng.poisson(7, (61, 105, 3)).astype(np.float32) / 255
        cls.image[12:42, 18:65] += 0.20

    def test_cached_mode_changes_preserve_exposure_and_restore_baseline(self):
        self.assertEqual(DEFAULT_ALGORITHM, "adaptive")
        baseline, maps = enhance(self.image, "adaptive_unified")
        cache = StageCache(self.image)
        for method in ("unified_local_cnn", "unified_local_rule", "unified_local_cnn"):
            current, diagnostic = enhance(self.image, method, cache=cache)
            fresh, _ = enhance(self.image, method)
            np.testing.assert_array_equal(current, fresh)
            np.testing.assert_array_equal(diagnostic["gain"], maps["gain"])
            control = diagnostic["regional_denoise_control"]
            self.assertGreater(float(np.ptp(control)), 0)
            self.assertTrue(np.all((control >= 0) & (control <= 1)))
            neutral, diagnostic = enhance(self.image, method, {"regional_strength": 0}, cache=cache)
            np.testing.assert_array_equal(neutral, baseline)
            self.assertTrue(np.all(diagnostic["regional_denoise_control"] == 0.5))

    def test_shared_exposure_encoder_runs_once(self):
        predictor = exposure_correction._exposure_prediction
        with patch.object(exposure_correction, "_exposure_prediction", wraps=predictor) as wrapped:
            for method in ("unified_local_cnn", "unified_split_chroma"):
                with self.subTest(method=method):
                    wrapped.reset_mock()
                    enhance(self.image, method)
                    self.assertEqual(wrapped.call_count, 1)

    def test_chroma_changes_do_not_change_exposure_or_luma(self):
        cache = StageCache(self.image)
        shared, baseline = enhance(self.image, "unified_local_cnn", cache=cache)
        split, maps = enhance(self.image, "unified_split_chroma", cache=cache)
        for key in ("gain", "denoise_weight", "regional_denoise_control"):
            np.testing.assert_array_equal(maps[key], baseline[key])
        control = maps["regional_chroma_control"]
        self.assertTrue(np.all((control >= maps["regional_denoise_control"]) & (control <= 1)))
        self.assertGreater(float(np.max(np.abs(split - shared))), 0)
        np.testing.assert_allclose(rgb_to_gray(split), rgb_to_gray(shared), rtol=0, atol=2e-7)
        neutral, maps = enhance(self.image, "unified_split_chroma", {"chroma_strength": 0}, cache=cache)
        np.testing.assert_array_equal(neutral, shared)
        np.testing.assert_array_equal(maps["regional_denoise_control"], maps["regional_chroma_control"])


if __name__ == "__main__":
    unittest.main()
