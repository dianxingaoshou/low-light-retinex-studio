import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from algorithms import enhance, resolve_parameters
from algorithms.fusion import enhance_auto
from algorithms.proposed import StageCache
from algorithms.stroke_protection import stroke_field
from image_io import save_png
from processing import Processor, export_run


class StrokeProtectionTests(unittest.TestCase):
    def setUp(self):
        noise = np.random.default_rng(42).normal(0, 0.005, (80, 120)).astype(np.float32)
        self.luma = 0.075 + noise
        self.luma[20:65, 15:17] += 0.036
        self.luma[20:65, 37:39] -= 0.035
        self.luma[12, 23] = 0.16
        self.luma[:, 90:] = 0.63
        self.image = np.repeat(self.luma[..., None], 3, axis=-1)

    def test_requires_linked_bright_or_dark_pixels_above_noise(self):
        luma = self.luma
        field = stroke_field(luma, np.full_like(luma, 0.005), np.full_like(luma, 3), np.ones_like(luma), 1)
        self.assertGreater(float(field[22:63, 15:17].mean()), 0.2)
        self.assertLess(float(field[22:63, 37:39].mean()), -0.2)
        self.assertEqual(field[12, 23], 0)
        self.assertIsNone(stroke_field(luma, np.zeros_like(luma), np.ones_like(luma), np.ones_like(luma), 1))

    def test_default_auto_protects_strokes_with_shared_cache_and_existing_gain(self):
        cache = StageCache(self.image)
        params = resolve_parameters("auto")
        enabled, diagnostics = enhance(self.image, "auto", cache=cache)
        disabled, baseline = enhance_auto(self.image, params, 1, cache, stroke_protection=False)
        restored, _ = enhance(self.image, "auto", cache=cache)

        np.testing.assert_array_equal(diagnostics["gain"], baseline["gain"])
        np.testing.assert_array_equal(enabled, restored)
        np.testing.assert_array_equal(enabled[:, 95:], self.image[:, 95:])
        self.assertNotIn("stroke_protection", baseline)
        self.assertGreater(float((enabled - disabled)[22:63, 15:17].mean()), 0)
        self.assertLess(float((enabled - disabled)[22:63, 37:39].mean()), 0)

    def test_desktop_and_cli_processor_export_stroke_map(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "dark-strokes.png"
            save_png(source, self.image)
            run = Processor().run(source, "auto")
            output = export_run(run, root)
            self.assertTrue((output / "stroke_protection.png").is_file())


if __name__ == "__main__":
    unittest.main()
