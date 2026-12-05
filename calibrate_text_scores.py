"""Fit separate monotone line-score calibrations using real OCR observations."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import fmean

from text_recognition import calibrated_exact_probability


Curve = tuple[tuple[float, float], ...]
BIN_COUNT = 6
PRIOR_OBSERVATIONS = 8
RELIABILITY_BINS = 10
ENGINE_FIELDS = {
    "tesseract": ("baseline_confidence", "baseline_exact"),
    "ppocr": ("candidate_confidence", "candidate_exact"),
}


@dataclass(frozen=True)
class CalibrationResult:
    curves: dict[str, Curve]
    out_of_fold: dict[str, dict[str, float]]
    metrics: list[dict]
    reliability: list[dict]


def calibration_domain(row: dict) -> bool:
    """Limit calibration to nonempty disagreements the PP-OCR route can decide."""
    if not row["triggered"] or row["baseline_empty"] or not row["candidate_eligible"]:
        return False
    if row["candidate_edits_from_baseline"] <= 0:
        return False
    return all(isinstance(row[field], (int, float)) and isfinite(row[field]) and 0 <= row[field] <= 100
               for field, _ in ENGINE_FIELDS.values())


def _monotone_rates(bins: list[tuple[float, float]]) -> list[float]:
    """Use weighted pool-adjacent-violators on smoothed successes and counts."""
    blocks = []
    for index, (successes, count) in enumerate(bins):
        blocks.append((index, successes, count))
        while len(blocks) > 1:
            _, left_successes, left_count = blocks[-2]
            end, right_successes, right_count = blocks[-1]
            if left_successes / left_count <= right_successes / right_count:
                break
            blocks[-2:] = [(end, left_successes + right_successes, left_count + right_count)]

    rates = []
    for end, successes, count in blocks:
        rates.extend([successes / count] * (end + 1 - len(rates)))
    return rates


def fit_line_calibration(scores: Sequence[float], exact: Sequence[int]) -> Curve:
    """Fit a smoothed isotonic curve using up to six occupied quantile bins."""
    if len(scores) == 0 or len(scores) != len(exact):
        raise ValueError("Expected paired scores and exact-read labels")
    if any(not isfinite(score) or not 0 <= score <= 100 for score in scores):
        raise ValueError("Line scores must be finite and lie in [0, 100]")
    if any(label not in (0, 1) for label in exact):
        raise ValueError("Exact-read labels must be binary")

    ordered = sorted(scores)
    size = len(ordered)
    cuts = sorted({ordered[part * size // BIN_COUNT] for part in range(1, BIN_COUNT)})
    buckets = defaultdict(list)
    for score, label in zip(scores, exact, strict=True):
        buckets[bisect_right(cuts, score)].append((score, label))

    prior = (sum(exact) + 1) / (size + 2)
    knots, counts = [], []
    for index in sorted(buckets):
        items = buckets[index]
        knots.append(fmean(score for score, _ in items))
        successes = sum(label for _, label in items) + PRIOR_OBSERVATIONS * prior
        counts.append((successes, len(items) + PRIOR_OBSERVATIONS))
    return tuple(zip(knots, _monotone_rates(counts), strict=True))


def _fit_curves(rows: Sequence[dict]) -> dict[str, Curve]:
    return {
        engine: fit_line_calibration([row[score] for row in rows], [row[exact] for row in rows])
        for engine, (score, exact) in ENGINE_FIELDS.items()
    }


def _predict(row: dict, curves: dict[str, Curve]) -> dict[str, float]:
    probabilities = {}
    for engine, (score, _) in ENGINE_FIELDS.items():
        probability = calibrated_exact_probability(row[score], curves[engine])
        if probability is None:
            raise ValueError("A calibration observation has no valid line probability")
        probabilities[engine + "_probability"] = probability
    return probabilities


def calibration_diagnostics(
    rows: Sequence[dict], predictions: dict[str, dict[str, float]], *, method: str = "calibrated_oof",
) -> tuple[list[dict], list[dict]]:
    """Compare raw and calibrated probabilities on the same scored photographs."""
    eligible = [row for row in rows if row["scene"] in predictions]
    if not eligible:
        return [], []
    metrics, reliability = [], []
    for engine, (score, exact) in ENGINE_FIELDS.items():
        labels = [row[exact] for row in eligible]
        raw = [row[score] / 100 for row in eligible]
        calibrated = [predictions[row["scene"]][engine + "_probability"] for row in eligible]
        for label, probabilities in (("raw", raw), (method, calibrated)):
            values = list(zip(probabilities, labels, strict=True))
            buckets = defaultdict(list)
            for probability, target in values:
                index = min(RELIABILITY_BINS - 1, int(probability * RELIABILITY_BINS))
                buckets[index].append((probability, target))

            ece = 0.0
            for index, members in sorted(buckets.items()):
                average = fmean(probability for probability, _ in members)
                observed = fmean(target for _, target in members)
                ece += len(members) * abs(average - observed) / len(values)
                reliability.append(dict(
                    engine=engine, method=label, bin_lower=index / RELIABILITY_BINS,
                    bin_upper=(index + 1) / RELIABILITY_BINS, samples=len(members),
                    mean_probability=average, exact_rate=observed,
                ))

            metrics.append(dict(
                engine=engine, method=label, samples=len(values),
                mean_probability=fmean(probabilities), exact_rate=fmean(labels),
                brier=fmean((p - y) ** 2 for p, y in values), ece=ece,
            ))
    return metrics, reliability


def calibrate_observations(rows: Sequence[dict]) -> CalibrationResult:
    """Generate leave-one-cohort-out probabilities before fitting all development rows."""
    if len(rows) != len({row["scene"] for row in rows}):
        raise ValueError("Calibration rows must come from distinct source photographs")
    eligible = [row for row in rows if calibration_domain(row)]
    cohorts = sorted({row["cohort"] for row in rows})
    if len(cohorts) < 2 or {row["cohort"] for row in eligible} != set(cohorts):
        raise ValueError("Need at least two source cohorts with eligible paired scores in each")

    out_of_fold = {}
    for cohort in cohorts:
        curves = _fit_curves([row for row in eligible if row["cohort"] != cohort])
        for row in eligible:
            if row["cohort"] == cohort:
                out_of_fold[row["scene"]] = _predict(row, curves)
    metrics, reliability = calibration_diagnostics(eligible, out_of_fold)
    return CalibrationResult(_fit_curves(eligible), out_of_fold, metrics, reliability)
