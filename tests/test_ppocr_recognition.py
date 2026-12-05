import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from ppocr_recognition import PPOCR, _ctc_reading, _decode_ctc, _input_tensor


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

    def test_character_scores_follow_ctc_runs_and_trimmed_text(self):
        characters = ("", "AB", "Z", " ")
        labels = [3, 3, 1, 1, 0, 1, 3, 2, 2, 3, 0]
        probabilities = np.zeros((len(labels), len(characters)), np.float32)
        probabilities[np.arange(len(labels)), labels] = [.56, .82, .55, .95, .99, .75, .72, .61, .97, .59, .9]
        text, confidence, scores = _decode_ctc(probabilities, characters, with_characters=True)
        self.assertEqual(text, "ABAB Z")
        self.assertEqual((text, confidence), _ctc_reading(probabilities, characters))
        self.assertAlmostEqual(confidence, (56 + 55 + 75 + 72 + 61 + 59) / 6, places=4)
        np.testing.assert_allclose(scores, [95, 95, 75, 75, 72, 97], rtol=1e-6)
        self.assertEqual(_decode_ctc(probabilities[:2], characters, with_characters=True), ("", 0.0, ()))

    def test_character_scores_use_a_single_inference(self):
        session = Mock()
        session.run.return_value = [np.array([[[0.1, 0.9]]], np.float32)]
        image = Image.new("RGB", (20, 10))
        with patch("ppocr_recognition._load_engine", return_value=(session, "image", ("", "A"))):
            text, confidence, scores = PPOCR(Path("model")).with_characters(image)
        session.run.assert_called_once()
        self.assertEqual(text, "A")
        self.assertAlmostEqual(confidence, 90, places=4)
        np.testing.assert_allclose(scores, [90], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
