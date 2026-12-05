import unittest

import numpy as np
from PIL import Image

from ppocr_recognition import _ctc_reading, _input_tensor


class PPocrRecognitionTests(unittest.TestCase):
    def test_ctc_distinguishes_repetitions_separated_by_blanks(self):
        characters = ("", "A", "B", " ")
        labels = [0, 1, 1, 0, 1, 3, 2, 2, 0]
        probabilities = np.zeros((len(labels), len(characters)), np.float32)
        probabilities[np.arange(len(labels)), labels] = 0.9
        text, confidence = _ctc_reading(probabilities, characters)
        self.assertEqual(text, "AA B")
        self.assertAlmostEqual(confidence, 90.0, places=4)
        self.assertEqual(_ctc_reading(probabilities[:1], characters), ("", 0.0))

    def test_input_uses_bgr_and_zero_right_padding(self):
        image = Image.new("RGB", (100, 50), (255, 0, 0))
        tensor = _input_tensor(image)
        self.assertEqual(tensor.shape, (1, 3, 48, 320))
        np.testing.assert_array_equal(tensor[0, :, 0, 95], [-1, -1, 1])
        np.testing.assert_array_equal(tensor[:, :, :, 96:], 0)


if __name__ == "__main__":
    unittest.main()
