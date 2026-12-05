import unittest
from unittest.mock import patch

import numpy as np

from algorithms import filters, proposed


class SelfGuidedFilterTests(unittest.TestCase):
    def test_shared_moments_match_distinct_inputs(self):
        guide = np.random.default_rng(318).uniform(0.1, 1, (13, 15)).astype(np.float32)
        guide[:8, :8] = 0.9
        with patch.object(filters, "box_means", wraps=filters.box_means) as box_means:
            fast = list(filters.guided_filter_scales(guide, guide, (1, 2, 5), 0.002))
        self.assertEqual(box_means.call_args_list[0].args[0].shape[-1], 2)
        general = filters.guided_filter_scales(guide, guide.copy(), (1, 2, 5), 0.002)
        for actual, expected in zip(fast, general, strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_large_self_guided_input_is_resampled_once(self):
        guide = np.random.default_rng(319).random((27, 1481), dtype=np.float32)
        with patch.object(proposed, "resize_bilinear", wraps=proposed.resize_bilinear) as resize:
            actual = proposed.estimate_illumination(guide, guide, (5, 16, 42), 0.002)
        # Two resizes are sufficient: downsample the guide and restore the output.
        self.assertEqual(resize.call_count, 2)
        self.assertLess(resize.call_args_list[0].args[1][1], guide.shape[1])
        expected = proposed.estimate_illumination(guide.copy(), guide, (5, 16, 42), 0.002)
        np.testing.assert_array_equal(actual, expected)
