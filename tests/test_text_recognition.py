import unittest

import numpy as np

from algorithms.text_views import prepare_text_views
from text_recognition import Reading, choose_reading, parse_tsv


class TextRecognitionTests(unittest.TestCase):
    def test_parse_words_and_confidence(self):
        text, confidence = parse_tsv("level\tconf\ttext\n1\t-1\t\n5\t95.0\tEXIT\n5\t80.0\t4\n")
        self.assertEqual(text, "EXIT 4")
        self.assertEqual(confidence, 92.0)

    def test_supported_candidate_beats_single_stronger_score(self):
        reads = (
            Reading("raw", "VALVE42", 95, 0.1),
            Reading("enhanced", "VALVE-42", 90, 0.1),
            Reading("local", "VALVE-42", 87, 0.1),
            Reading("binary", "VALVE-42", 90, 0.1, distinct=False),
        )
        selected, highest, agreement, review = choose_reading(reads)
        self.assertEqual(highest.view, "raw")
        self.assertEqual(selected.text, "VALVE-42")
        self.assertEqual(agreement, 2)
        self.assertTrue(review)

    def test_duplicate_views_never_count_as_independent_agreement(self):
        selected, _, agreement, review = choose_reading((
            Reading("raw", "EXIT", 96, 0.1),
            Reading("enhanced", "EXIT", 96, 0.1, distinct=False),
        ))
        self.assertEqual(selected.text, "EXIT")
        self.assertEqual(agreement, 1)
        self.assertTrue(review)

    def test_four_views_share_geometry_on_constant_dark_crop(self):
        image = np.full((24, 54, 3), 0.04, dtype=np.float32)
        views = prepare_text_views(image, image)
        self.assertEqual(set(views), {"raw", "enhanced", "local", "binary"})
        self.assertEqual({p.size for p in views.values()}, {(182, 92)})
        self.assertTrue(np.array_equal(np.asarray(views["raw"]), np.asarray(views["enhanced"])))


if __name__ == "__main__":
    unittest.main()
