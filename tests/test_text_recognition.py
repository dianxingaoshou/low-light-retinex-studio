import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from algorithms.text_views import prepare_text_views
from text_recognition import Reading, choose_reading, parse_tsv, read_text_with_protection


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

    def test_roi_adopts_only_stronger_matching_evidence(self):
        views = {name: Image.new("L", (8, 8), idx)
                 for idx, name in enumerate(("raw", "enhanced", "local", "binary"))}
        protected = Image.new("L", (8, 8), 5)
        original_reads = [("ID  01", 86, 0), ("ID  01", 88, 0), ("ID  01", 87, 0), ("", 0, 0)]
        cases = [
            (("ID 01", 92, 0), "accepted"),
            (("ID 02", 92, 0), "disagreement"),
            (("ID 01", 69, 0), "low_confidence"),
            (("ID 01", 85, 0), "lower_confidence"),
            (ValueError("OCR failed"), "candidate_error"),
        ]
        for reading, reason in cases:
            with (self.subTest(reason=reason),
                  patch("text_recognition.prepare_text_views", return_value=views),
                  patch("text_recognition.prepare_protected_text_view", return_value=protected),
                  patch("text_recognition.recognize", side_effect=[*original_reads, reading])):
                route = read_text_with_protection(None, None, lambda: object(), object())
                self.assertEqual(route.reason, reason)
                self.assertEqual(route.result.selected.text, "ID  01")
                if reason == "accepted":
                    self.assertIs(route.result.evidence, protected)
                else:
                    self.assertIs(route.result, route.baseline)

    def test_roi_skips_untrusted_baseline_and_reuses_duplicate_ocr(self):
        views = {name: Image.new("L", (8, 8), idx)
                 for idx, name in enumerate(("raw", "enhanced", "local", "binary"))}
        candidate = Mock()
        with (patch("text_recognition.prepare_text_views", return_value=views),
              patch("text_recognition.recognize", return_value=("EXIT", 60, 0))):
            route = read_text_with_protection(None, None, candidate, object())
        self.assertEqual(route.reason, "baseline_review")
        self.assertIs(route.result, route.baseline)
        candidate.assert_not_called()

        with (patch("text_recognition.prepare_text_views", return_value=views),
              patch("text_recognition.prepare_protected_text_view", return_value=views["enhanced"]),
              patch("text_recognition.recognize", return_value=("EXIT", 90, 0)) as ocr):
            route = read_text_with_protection(None, None, candidate, object())
        self.assertEqual(route.reason, "unchanged")
        self.assertIs(route.result, route.baseline)
        self.assertEqual(ocr.call_count, 4)


if __name__ == "__main__":
    unittest.main()
