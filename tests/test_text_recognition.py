import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from algorithms.text_views import prepare_rescue_views, prepare_text_views
from ppocr_recognition import PPOCR, PPOCRUnavailable
from text_recognition import (
    GUARDED_PPOCR_POLICY, Engine, PPOCRCalibratedGuard, PPOCRCalibratedRule, PPOCRCharacterGuard,
    PPOCRDisagreement, PPOCRPolicy, PPOCRReplacementGuard, Reading, calibrated_exact_probability,
    choose_ppocr_candidate, choose_reading, parse_tsv, ppocr_character_evidence,
    ppocr_replacement_difference, read_text_with_ppocr, read_text_with_protection, read_text_with_rescue,
)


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

    def test_rescue_views_share_geometry_and_use_different_pixel_transforms(self):
        image = np.broadcast_to(np.linspace(0.08, 0.3, 36, dtype=np.float32)[None, :, None],
                                (20, 36, 3)).copy()
        image[4:16, 12:15] -= 0.05
        gray, binary = prepare_rescue_views(image, image, None)
        self.assertEqual(gray.size, binary.size)
        self.assertGreater(np.unique(gray).size, 2)
        self.assertEqual(set(np.unique(binary)), {0, 255})

    def test_weak_baseline_is_replaced_only_by_two_matching_confident_readings(self):
        views = {name: Image.new("L", (8, 8), idx)
                 for idx, name in enumerate(("raw", "enhanced", "local", "binary"))}
        gray, binary = Image.new("L", (8, 8), 6), Image.new("L", (8, 8), 7)
        original = [("A-10", 61, 0)] * 4
        cases = [
            (("A-18", 92, 0), ("A-18", 85, 0), "rescued", 2),
            (("A-18", 92, 0), ("A18", 86, 0), "disagreement", 2),
            (("A-18", 79, 0), ("A-18", 92, 0), "low_confidence", 1),
            (("A-18", 92, 0), ("A-18", 79, 0), "low_confidence", 2),
            (("A-18", 92, 0), ValueError("failed OCR"), "candidate_error", 2),
        ]
        for first, second, reason, calls in cases:
            with (self.subTest(reason=reason),
                  patch("text_recognition.prepare_text_views", return_value=views),
                  patch("text_recognition.prepare_rescue_views", return_value=(gray, binary)),
                  patch("text_recognition.recognize", side_effect=[*original, first, second])):
                route = read_text_with_rescue(None, None, lambda: None, object())
                self.assertEqual(route.reason, reason)
                self.assertEqual(route.ocr_calls, calls)
                if reason == "rescued":
                    self.assertEqual(route.result.selected.text, "A-18")
                    self.assertFalse(route.result.needs_review)
                    self.assertIs(route.result.evidence, gray)
                else:
                    self.assertIs(route.result, route.baseline)

    def test_rescue_does_not_retry_strong_baselines_or_two_identical_images(self):
        views = {name: Image.new("L", (8, 8), idx)
                 for idx, name in enumerate(("raw", "enhanced", "local", "binary"))}
        candidate = Mock()
        with (patch("text_recognition.prepare_text_views", return_value=views),
              patch("text_recognition.recognize", return_value=("EXIT", 70, 0))):
            route = read_text_with_rescue(None, None, candidate, object())
        self.assertEqual(route.reason, "baseline_confident")
        self.assertIs(route.result, route.baseline)
        candidate.assert_not_called()

        same = Image.new("L", (8, 8), 6)
        with (patch("text_recognition.prepare_text_views", return_value=views),
              patch("text_recognition.prepare_rescue_views", return_value=(same, same.copy())),
              patch("text_recognition.recognize", return_value=("", 0, 0)) as ocr):
            route = read_text_with_rescue(None, None, candidate, object())
        self.assertEqual(route.reason, "identical_views")
        self.assertIs(route.result, route.baseline)
        self.assertEqual(ocr.call_count, 4)

    def test_ppocr_uses_separate_blank_and_replacement_rules(self):
        policy = PPOCRPolicy("enhanced", 85, 95)
        candidate = (Reading("ppocr_enhanced", "A-12", 90, 0),)
        self.assertEqual(choose_ppocr_candidate(Reading("raw", "", 0, 0), candidate, policy),
                         (candidate[0], "rescued"))
        self.assertEqual(choose_ppocr_candidate(Reading("raw", "A-13", 60, 0), candidate, policy),
                         (None, "low_confidence"))
        conflicting = (*candidate, Reading("ppocr_raw", "A12", 99, 0))
        self.assertEqual(
            choose_ppocr_candidate(Reading("raw", "", 0, 0), conflicting, PPOCRPolicy("agree", 85, 95)),
            (None, "disagreement"),
        )

    def test_ppocr_route_only_calls_second_model_on_weak_reading(self):
        image = np.full((20, 36, 3), 0.2, dtype=np.float32)
        engine = Engine(Path("fixed-test-engine"))
        recognizer = Mock(return_value=("A-12", 98))
        policy = PPOCRPolicy("enhanced", 85, 95)
        with patch("text_recognition.recognize", return_value=("A-13", 85, 0)):
            route = read_text_with_ppocr(image, image, engine, ppocr=recognizer, policy=policy)
        self.assertEqual(route.reason, "baseline_confident")
        self.assertIs(route.result, route.baseline)
        recognizer.assert_not_called()
        with patch("text_recognition.recognize", return_value=("A-13", 52, 0)):
            route = read_text_with_ppocr(image, image, engine, ppocr=recognizer, policy=policy)
        self.assertEqual(route.reason, "rescued")
        self.assertEqual(route.result.selected.text, "A-12")
        self.assertEqual(route.ocr_calls, 1)
        recognizer.assert_called_once()
        self.assertEqual(recognizer.call_args.args[0].mode, "RGB")

        with patch("text_recognition.recognize", return_value=("A-13", 52, 0)):
            route = read_text_with_ppocr(image, image, engine, ppocr=Mock(side_effect=PPOCRUnavailable("missing")),
                                         policy=policy)
        self.assertEqual(route.reason, "model_unavailable")
        self.assertIs(route.result, route.baseline)

    def test_ppocr_nonempty_replacements_check_both_scores_and_character_difference(self):
        # Use a fixed example policy to check the gate independently of calibration.
        policy = PPOCRPolicy("raw", 60, 85, PPOCRReplacementGuard(45, 20, 0.5))
        cases = [
            ("", 0, "A-12", 60, "rescued"),
            ("A-13", 45.1, "AW12", 98, "policy_declined"),
            ("A-13", float("nan"), "AW12", 98, "policy_declined"),
            ("A-13", 40, "AW12", 84.9, "low_confidence"),
            ("A-13", 10, "a13", 99, "formatting_difference"),
            ("A-13", 10, "B-78", 99, "replacement_disagreement"),
            ("A-13", 20.1, "A-12", 99, "replacement_disagreement"),
            ("A-13", 20, "A-12", 85, "rescued"),
            ("A-13", 45, "AW12", 85, "rescued"),
        ]
        for before, tess_score, after, pp_score, reason in cases:
            with self.subTest(before=before, tess_score=tess_score, after=after, pp_score=pp_score):
                candidate = Reading("ppocr_raw", after, pp_score, 0)
                expected = candidate if reason == "rescued" else None
                self.assertEqual(
                    choose_ppocr_candidate(Reading("raw", before, tess_score, 0), (candidate,), policy),
                    (expected, reason),
                )

    def test_ppocr_cutoff_skips_inference_or_keeps_exact_first_result(self):
        image = np.full((20, 36, 3), 0.2, dtype=np.float32)
        engine = Engine(Path("fixed-test-engine"))
        policy = PPOCRPolicy("raw", 60, 85, PPOCRReplacementGuard(45, 20, 0.5))
        recognizer = Mock(return_value=("A-12", 99))
        with patch("text_recognition.recognize", return_value=("A-13", 46, 0)):
            route = read_text_with_ppocr(image, image, engine, ppocr=recognizer, policy=policy)
        self.assertIs(route.result, route.baseline)
        self.assertEqual((route.reason, route.ocr_calls), ("policy_declined", 0))
        recognizer.assert_not_called()

        with patch("text_recognition.recognize", return_value=("A-13", 45, 0)):
            route = read_text_with_ppocr(image, image, engine, ppocr=recognizer, policy=policy)
        self.assertIs(route.result, route.baseline)
        self.assertEqual((route.reason, route.ocr_calls), ("replacement_disagreement", 1))
        self.assertEqual(route.candidates[0].text, "A-12")

        with patch("text_recognition.recognize", return_value=("", 0, 0)):
            route = read_text_with_ppocr(image, image, engine, ppocr=recognizer, policy=policy)
        self.assertEqual((route.reason, route.ocr_calls), ("rescued", 1))
        self.assertTrue(route.result.needs_review)

    def test_ppocr_edit_fraction_uses_the_longer_normalized_read(self):
        self.assertEqual(ppocr_replacement_difference("Ａ-12", "a12"), (0, 0))
        self.assertEqual(ppocr_replacement_difference("A-12", "a123"), (1, 0.25))
        self.assertEqual(ppocr_replacement_difference("", ""), (0, 0))

    def test_ppocr_guard_preserves_one_character_differences(self):
        baseline = Reading("raw", "A-13", 27, 0)
        for text in ("A-12", "A-132", "A-1"):
            with self.subTest(text=text):
                candidate = Reading("ppocr_raw", text, 99, 0)
                self.assertEqual(choose_ppocr_candidate(baseline, (candidate,), GUARDED_PPOCR_POLICY),
                                 (None, "replacement_disagreement"))
                self.assertEqual(choose_ppocr_candidate(baseline, (candidate,), PPOCRPolicy("raw", 60, 60)),
                                 (candidate, "rescued"))

    def test_ppocr_uses_disputed_character_score_and_distinct_view_votes(self):
        baseline = Reading("raw", "Ａ-01", 40, 0)
        views = (
            baseline, Reading("enhanced", "A01", 40, 0), Reading("local", "A02", 30, 0),
            Reading("binary", "Ａ-01", 40, 0, distinct=False),
        )
        policy = PPOCRPolicy("raw", 60, 60, character_guard=PPOCRCharacterGuard(90, 1, True))
        for score, outcome in ((82, "character_evidence_weak"), (94, "rescued")):
            with self.subTest(score=score):
                candidate = Reading("ppocr_raw", "a02", 99, 0, character_confidences=(99, 99, score))
                self.assertEqual(ppocr_character_evidence(baseline, candidate, views),
                                 PPOCRDisagreement("substitution", 2, 1, score))
                self.assertEqual(choose_ppocr_candidate(baseline, (candidate,), policy, tesseract_views=views)[1],
                                 outcome)
        self.assertEqual(choose_ppocr_candidate(baseline, (candidate,), policy, tesseract_views=views[:2])[1],
                         "character_evidence_weak")

    def test_ppocr_repeated_characters_use_all_alignments_and_deletion_anchors(self):
        short = Reading("raw", "A1", 40, 0)
        long = Reading("ppocr_raw", "AA1", 96, 0, character_confidences=(95, 78, 97))
        self.assertEqual(ppocr_character_evidence(short, long, (short,)),
                         PPOCRDisagreement("insertion", 1, 0, 78))
        pp_short = Reading("ppocr_raw", "A1", 96, 0, character_confidences=(98, 95))
        tess_long = Reading("raw", "AA1", 40, 0)
        evidence = ppocr_character_evidence(tess_long, pp_short, (tess_long, short))
        guard = PPOCRCharacterGuard(90, 2, True)
        self.assertEqual(evidence, PPOCRDisagreement("deletion", 1, 1, 95))
        self.assertTrue(guard.accepts(evidence))
        self.assertFalse(guard.accepts(ppocr_character_evidence(tess_long, pp_short, (tess_long,))))
        missing = Reading("ppocr_raw", "AB1", 99, 0)
        self.assertIsNone(ppocr_character_evidence(tess_long, missing, (tess_long,)).character_confidence)

    def test_ppocr_requests_details_only_for_nonempty_first_read(self):
        image = np.full((20, 36, 3), 0.2, dtype=np.float32)
        engine = Engine(Path("fixed-test-engine"))
        policy = PPOCRPolicy("raw", 60, 60, character_guard=PPOCRCharacterGuard(90, 2, False))
        recognizer = Mock(spec=PPOCR, return_value=("A12", 95))
        recognizer.with_characters.return_value = ("A12", 95, (99, 99, 95))
        with patch("text_recognition.recognize", return_value=("", 0, 0)):
            route = read_text_with_ppocr(image, image, engine, ppocr=recognizer, policy=policy)
        self.assertEqual((route.reason, route.ocr_calls), ("rescued", 1))
        recognizer.assert_called_once()
        recognizer.with_characters.assert_not_called()
        recognizer.reset_mock()

        with patch("text_recognition.recognize", return_value=("B34", 50, 0)):
            route = read_text_with_ppocr(image, image, engine, ppocr=recognizer, policy=policy)
        self.assertEqual((route.reason, route.ocr_calls), ("rescued", 1))
        recognizer.assert_not_called()
        recognizer.with_characters.assert_called_once()

        repeated_view = Image.new("L", (8, 8))
        views = dict.fromkeys(("raw", "enhanced", "local", "binary"), repeated_view)
        recognizer.reset_mock()
        with (patch("text_recognition.prepare_text_views", return_value=views),
              patch("text_recognition.recognize", return_value=("A13", 50, 0))):
            route = read_text_with_ppocr(image, image, engine, ppocr=recognizer, policy=policy)
        self.assertEqual((route.reason, route.result.selected.text, route.ocr_calls), ("rescued", "A12", 1))
        recognizer.assert_not_called()
        recognizer.with_characters.assert_called_once()

    def test_calibration_interpolates_only_valid_confidence_scores(self):
        knots = ((10.0, 0.2), (30.0, 0.6), (90.0, 0.9))
        self.assertEqual(calibrated_exact_probability(0, knots), 0.2)
        self.assertAlmostEqual(calibrated_exact_probability(20, knots), 0.4)
        self.assertEqual(calibrated_exact_probability(30, knots), 0.6)
        self.assertEqual(calibrated_exact_probability(100, knots), 0.9)
        for value in (-1, 101, float("nan"), float("inf")):
            self.assertIsNone(calibrated_exact_probability(value, knots))
        self.assertIsNone(calibrated_exact_probability(50, ()))

    def test_calibrated_ppocr_uses_independent_rules_for_one_and_multiple_edits(self):
        calibrated = PPOCRCalibratedGuard(
            ((0, 0.1), (70, 0.4)), ((30, 0.65), (95, 0.9)),
            PPOCRCalibratedRule(0.7, 0.35, min_character_confidence=95, max_vote_margin=2),
            PPOCRCalibratedRule(0.6, 0.3, max_edit_fraction=0.7),
        )
        policy = PPOCRPolicy("raw", 60, 60, calibrated_guard=calibrated)
        baseline = Reading("raw", "A-13", 50, 0)
        for text, raw_score, scores, reason in (
            ("A-12", 55, (99, 99, 99, 82), "calibrated_evidence_weak"),
            ("A-12", 55, (99, 99, 99, 96), "rescued"),
            ("A-42", 55, (), "rescued"),
            ("B-42", 90, (), "calibrated_evidence_weak"),
            ("A13", 55, (), "low_confidence"),
            ("A13", 90, (), "rescued"),
        ):
            with self.subTest(text=text, raw_score=raw_score, scores=scores):
                candidate = Reading("ppocr_raw", text, raw_score, 0, character_confidences=scores)
                self.assertEqual(
                    choose_ppocr_candidate(baseline, (candidate,), policy, tesseract_views=(baseline,))[1],
                    reason,
                )
        empty = Reading("raw", "", 0, 0)
        for raw_score, reason in ((55, "low_confidence"), (60, "rescued")):
            candidate = Reading("ppocr_raw", "A12", raw_score, 0)
            self.assertEqual(choose_ppocr_candidate(empty, (candidate,), policy)[1], reason)
        bounded = PPOCRCalibratedGuard(
            calibrated.tesseract_knots, calibrated.ppocr_knots, calibrated.single, calibrated.multiple,
            min_ppocr_score=30,
        )
        self.assertFalse(bounded.accepts(50, 29, 2, 2 / 3))
        self.assertTrue(bounded.accepts(50, 30, 2, 2 / 3))

    def test_line_only_calibration_runs_ocr_once_without_character_scores(self):
        image = np.full((20, 36, 3), 0.2, dtype=np.float32)
        engine = Engine(Path("fixed-test-engine"))
        rule = PPOCRCalibratedRule(0.5, 0.2)
        guard = PPOCRCalibratedGuard(((50, 0.2),), ((50, 0.75),), rule, rule)
        policy = PPOCRPolicy("raw", 60, 60, calibrated_guard=guard)
        recognizer = Mock(spec=PPOCR, return_value=("A-12", 50))
        with patch("text_recognition.recognize", return_value=("A-13", 50, 0)):
            route = read_text_with_ppocr(image, image, engine, ppocr=recognizer, policy=policy)
        self.assertEqual((route.reason, route.result.selected.text, route.ocr_calls), ("rescued", "A-12", 1))
        recognizer.assert_called_once()
        recognizer.with_characters.assert_not_called()


if __name__ == "__main__":
    unittest.main()
