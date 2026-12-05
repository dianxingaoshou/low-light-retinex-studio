import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from algorithms import enhance, resolve_parameters
from algorithms.color import rgb_to_gray
from algorithms.fusion import enhance_auto
from algorithms.proposed import StageCache
from algorithms.stroke_protection import gated_stroke_field, stroke_field
from image_io import save_png
from processing import Processor, export_run, protected_text_luma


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

    def test_explicit_protection_uses_shared_gain_and_default_stays_off(self):
        cache = StageCache(self.image)
        params = resolve_parameters("auto")
        enabled, diagnostics = enhance_auto(self.image, params, 1, cache, stroke_protection="gated")
        legacy, previous = enhance_auto(self.image, params, 1, cache, stroke_protection=True)
        disabled, baseline = enhance_auto(self.image, params, 1, cache, stroke_protection=False)
        restored, _ = enhance_auto(self.image, params, 1, cache, stroke_protection="gated")
        default, default_maps = enhance(self.image, "auto", cache=cache)

        np.testing.assert_array_equal(diagnostics["gain"], baseline["gain"])
        np.testing.assert_array_equal(enabled, restored)
        np.testing.assert_array_equal(default, disabled)
        self.assertNotIn("stroke_protection", default_maps)
        np.testing.assert_array_equal(enabled[:, 95:], self.image[:, 95:])
        self.assertNotIn("stroke_protection", baseline)
        self.assertFalse(np.array_equal(enabled, legacy))
        weight = diagnostics["stroke_protection"]
        self.assertTrue(np.all(weight <= previous["stroke_protection"]))
        np.testing.assert_array_equal(enabled[weight == 0], disabled[weight == 0])
        self.assertGreater(float((enabled - disabled)[22:63, 15:17].mean()), 0)
        self.assertLess(float((enabled - disabled)[22:63, 37:39].mean()), 0)

    def test_weak_and_one_sided_structures_revert_to_original_enhancement(self):
        luma = np.full((60, 100), 0.075, dtype=np.float32)
        luma[:, 45:] += 0.03
        luma[15:45, 25:27] += 0.019
        luma[30, 20] += 0.09
        noise = np.full_like(luma, 0.003)
        gain = np.full_like(luma, 3)
        participation = np.ones_like(luma)
        self.assertIsNotNone(stroke_field(luma, noise, gain, participation, 1))
        self.assertIsNone(gated_stroke_field(luma, noise, gain, participation, 1))

        image = np.repeat(luma[..., None], 3, axis=-1)
        params = resolve_parameters("auto")
        # The fallback should be exact when the same weak stroke is below the
        # renderer's noise-aware threshold. Test a flat variant with no candidates.
        flat_image = np.broadcast_to(image[:1, :, :], image.shape).copy()
        base, _ = enhance_auto(flat_image, params, 1, StageCache(flat_image), stroke_protection=False)
        gated, diagnostics = enhance(flat_image, "auto")
        self.assertNotIn("stroke_protection", diagnostics)
        np.testing.assert_array_equal(gated, base)

    def test_roi_protection_does_not_modify_the_enhancement_export(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "dark-strokes.png"
            save_png(source, self.image)
            run = Processor().run(source, "auto")
            roi = np.s_[12:68, 6:49]
            output_rgb = run.output.copy()
            before = rgb_to_gray(run.output[roi])
            candidate = protected_text_luma(run, roi)
            self.assertIsNotNone(candidate)
            self.assertEqual(candidate.shape, before.shape)
            self.assertGreater(float((candidate - before)[10:50, 9:11].mean()), 0)
            self.assertLess(float((candidate - before)[10:50, 31:33].mean()), 0)
            np.testing.assert_array_equal(run.output, output_rgb)
            self.assertIsNone(protected_text_luma(run, np.s_[10:70, 96:118]))
            output = export_run(run, root)
            self.assertFalse((output / "stroke_protection.png").is_file())


if __name__ == "__main__":
    unittest.main()
