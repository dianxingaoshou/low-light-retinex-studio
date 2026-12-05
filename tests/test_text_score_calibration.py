import unittest

from calibrate_text_scores import calibrate_observations, calibration_domain, fit_line_calibration
from text_recognition import calibrated_exact_probability


def evidence(scene, cohort, tesseract_score, ppocr_score, tesseract_exact, ppocr_exact):
    return dict(
        scene=scene, cohort=cohort, triggered=1, baseline_empty=0, candidate_eligible=1,
        candidate_edits_from_baseline=1, baseline_confidence=tesseract_score,
        candidate_confidence=ppocr_score, baseline_exact=tesseract_exact, candidate_exact=ppocr_exact,
    )


class TextScoreCalibrationTests(unittest.TestCase):
    def test_monotone_curve_pools_reversed_evidence_and_smooths_small_samples(self):
        curve = fit_line_calibration([5, 20, 40, 70, 90, 95], [1, 1, 0, 0, 1, 0])
        self.assertEqual([score for score, _ in curve], [5, 20, 40, 70, 90, 95])
        probabilities = [probability for _, probability in curve]
        self.assertEqual(probabilities, sorted(probabilities))
        self.assertTrue(all(0 < value < 1 for value in probabilities))
        self.assertEqual(calibrated_exact_probability(0, curve), probabilities[0])
        self.assertEqual(calibrated_exact_probability(100, curve), probabilities[-1])

    def test_tied_scores_form_one_finite_knot(self):
        self.assertEqual(fit_line_calibration([99.9, 99.9], [0, 1]), ((99.9, 0.5),))

    def test_only_paired_nonempty_actual_disagreements_enter_calibration(self):
        row = evidence("a", "old", 45, 50, 0, 1)
        self.assertTrue(calibration_domain(row))
        for change in (
            dict(triggered=0), dict(baseline_empty=1), dict(candidate_eligible=0),
            dict(candidate_edits_from_baseline=0), dict(baseline_confidence=float("nan")),
            dict(candidate_confidence=""),
        ):
            with self.subTest(change=change):
                self.assertFalse(calibration_domain(dict(row, **change)))

    def test_out_of_fold_predictions_do_not_use_the_excluded_cohorts_labels(self):
        rows = [
            evidence("a", "old", 30, 80, 1, 0),
            evidence("b", "old", 55, 94, 0, 0),
            evidence("c", "new", 30, 80, 0, 1),
            evidence("d", "new", 55, 94, 0, 1),
        ]
        before = calibrate_observations(rows)
        changed = [dict(rows[0], baseline_exact=0, candidate_exact=1), *rows[1:]]
        after = calibrate_observations(changed)
        self.assertEqual(before.out_of_fold["a"], after.out_of_fold["a"])
        self.assertEqual(before.out_of_fold["b"], after.out_of_fold["b"])
        self.assertNotEqual(before.out_of_fold["c"], after.out_of_fold["c"])
        self.assertEqual(set(before.curves), {"tesseract", "ppocr"})
        self.assertEqual({item["samples"] for item in before.metrics}, {4})
        self.assertEqual({item["method"] for item in before.metrics}, {"raw", "calibrated_oof"})

    def test_reused_photo_cannot_appear_in_more_than_one_fold(self):
        rows = [evidence("a", "old", 30, 80, 0, 1), evidence("a", "new", 40, 83, 0, 1)]
        with self.assertRaisesRegex(ValueError, "distinct source"):
            calibrate_observations(rows)
