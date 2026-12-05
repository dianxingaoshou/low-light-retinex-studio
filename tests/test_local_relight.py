import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from algorithms import DEFAULT_ALGORITHM, DEFAULT_APP_ALGORITHM, enhance, exposure_correction
from algorithms.local_white_balance import _encode, local_white_balance
from algorithms.proposed import StageCache
from image_io import save_png
from processing import Processor, export_run, load_preset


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

    def test_automatic_treats_dark_and_bright_areas_differently(self):
        self.assertEqual(DEFAULT_APP_ALGORITHM, "auto")
        cache = StageCache(self.image)
        result, maps = enhance(self.image, DEFAULT_APP_ALGORITHM, cache=cache)
        shadow, normal = np.s_[20:64, 10:30], np.s_[20:64, 96:116]
        self.assertGreater(float(result[shadow].mean() - self.image[shadow].mean()), 0.04)
        np.testing.assert_array_equal(result[normal], self.image[normal])
        half, _ = enhance(self.image, DEFAULT_APP_ALGORITHM, {"auto_strength": 0.5}, cache=cache)
        self.assertLess(float(half[shadow].mean()), float(result[shadow].mean()))
        off, diag = enhance(self.image, DEFAULT_APP_ALGORITHM, {"auto_strength": 0}, cache=cache)
        np.testing.assert_array_equal(off, self.image)
        np.testing.assert_array_equal(diag["gain"], np.ones_like(maps["gain"]))

    def test_automatic_balance_requires_color_evidence(self):
        gray = np.linspace(0.04, 0.4, 128, dtype=np.float32)
        linear = np.broadcast_to(gray[:, None, None], (128, 128, 3))
        neutral = _encode(linear)
        unchanged, neutral_maps = local_white_balance(neutral, neutral, 0.65, automatic=True)
        np.testing.assert_array_equal(unchanged, neutral)
        self.assertFalse(np.any(neutral_maps["white_balance_shift"]))
        warm = _encode(linear * np.array([1.7, 1, 0.65], dtype=np.float32))
        corrected, _ = local_white_balance(warm, warm, 0.65, automatic=True)
        self.assertLess(float(np.ptp(corrected, axis=-1).mean()), float(np.ptp(warm, axis=-1).mean()))

    def test_automatic_export_has_gain_map_and_only_the_public_preset(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "mixed.png"
            save_png(source, self.image)
            run = Processor().run(source, DEFAULT_APP_ALGORITHM, {"auto_strength": 0.5})
            result = export_run(run, folder)
            self.assertTrue((result / "gain.png").is_file())
            self.assertEqual(load_preset(result / "preset.json"), (DEFAULT_APP_ALGORITHM, {"auto_strength": 0.5}))


if __name__ == "__main__":
    unittest.main()
