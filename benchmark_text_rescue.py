"""Measure confidence-triggered OCR rescue on a frozen real-photo holdout."""

import argparse
import os

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

import json
import platform
import subprocess
from collections import Counter
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import numpy as np
from PIL import __version__ as pillow_version

from algorithms import resolve_parameters
from benchmark_mill_ocr import MODEL_SHA256, digest, write_csv
from benchmark_stroke_gate import samples
from benchmark_stroke_roi import enhance_run, make_fixture, score_reading
from prepare_extended_textocr import ANNOTATIONS_HASH, ROOT
from processing import protected_text_luma
from text_recognition import (
    MIN_OCR_CONFIDENCE, MIN_RESCUE_CONFIDENCE, _agreement_key, read_text_region, read_text_with_rescue,
    resolve_engine, text_key,
)


BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 713
SOURCES = (
    "benchmark_text_rescue.py", "benchmark_stroke_gate.py", "benchmark_stroke_roi.py",
    "algorithms/adaptive.py", "algorithms/fusion.py", "algorithms/stroke_protection.py",
    "algorithms/text_views.py", "processing.py", "text_recognition.py",
)


def photo_groups(rows):
    yield "all", rows
    for name, triggered in (("triggered", True), ("not_triggered", False)):
        subset = [row for row in rows if row["triggered"] == triggered]
        if subset:
            yield name, subset


def verify_route(run, baseline, routed):
    original = baseline.selected
    tracked = routed.baseline.selected
    if (original.text, original.view, original.confidence, baseline.needs_review) != (
        tracked.text, tracked.view, tracked.confidence, routed.baseline.needs_review,
    ):
        raise ValueError(f"Rescue altered the baseline before routing: {run.source.name}")
    triggered = not text_key(original.text) or original.confidence < MIN_OCR_CONFIDENCE
    accepted = routed.result is not routed.baseline
    if accepted != (routed.reason == "rescued"):
        raise ValueError(f"Declined rescue must retain the baseline result: {run.source.name}")
    if not triggered and (routed.candidates or routed.candidate_seconds or routed.ocr_calls or accepted):
        raise ValueError(f"High-confidence baseline invoked rescue: {run.source.name}")
    if accepted:
        selected = routed.result.selected
        readings = routed.candidates
        if (len(readings) != 2 or len({reading.view for reading in readings}) != 2
                or any(not text_key(reading.text) or not reading.confidence >= MIN_RESCUE_CONFIDENCE
                       for reading in readings)
                or any(_agreement_key(reading.text) != _agreement_key(selected.text) for reading in readings)):
            raise ValueError(f"Rescue accepted without two reliable matching readings: {run.source.name}")
    return triggered, accepted


def compare_roi(run, roi, engine, index, repeats):
    original, enhanced = run.original[roi], run.output[roi]
    routes = (
        ("baseline", lambda: read_text_region(original, enhanced, engine)),
        ("rescue", lambda: read_text_with_rescue(original, enhanced, lambda: protected_text_luma(run, roi), engine)),
    )
    times = {name: [] for name, _ in routes}
    candidate_times = []
    previous = None
    for repeat in range(repeats):
        reports = {}
        order = routes if (index + repeat) % 2 == 0 else routes[::-1]
        for name, recognize in order:
            start = perf_counter()
            reports[name] = recognize()
            times[name].append((perf_counter() - start) * 1000)

        baseline, routed = reports["baseline"], reports["rescue"]
        triggered, accepted = verify_route(run, baseline, routed)
        signature = (baseline.selected.text, baseline.selected.confidence, routed.result.selected.text,
                     routed.result.needs_review, routed.reason, accepted, routed.ocr_calls,
                     tuple((r.view, r.text, r.confidence, r.distinct) for r in routed.candidates))
        if previous is not None and signature != previous:
            raise ValueError(f"Repeated fixed OCR produced an inconsistent result: {run.source.name}")
        previous = signature
        candidate_times.append(routed.candidate_seconds * 1000)
    return baseline, routed, triggered, accepted, median(times["baseline"]), median(times["rescue"]), median(candidate_times)


def evaluate(data, params, engine, repeats):
    scores, timings = [], []
    for index, (record, label, original, roi) in enumerate(data):
        name = record.get("filename") or f"{record['image_id']}.jpg"
        run = enhance_run(original, params, Path(name))
        baseline, routed, triggered, accepted, before_ms, after_ms, candidate_ms = compare_roi(
            run, roi, engine, index, repeats,
        )
        identity = dict(scene=record["image_id"], annotation_id=record["id"], triggered=int(triggered))
        for method, result in (("baseline", baseline), ("rescue", routed.result)):
            result_row = score_reading(identity, method, "selection", label, result.selected, int(result.needs_review))
            result_row["confidence"] = result.selected.confidence
            scores.append(result_row)
        height, width = original[roi].shape[:2]
        timings.append(dict(
            **identity, width=original.shape[1], height=original.shape[0], roi_width=width, roi_height=height,
            full_auto_ms=run.seconds * 1000, baseline_roi_ms=before_ms, rescue_roi_ms=after_ms,
            extra_roi_ms=after_ms - before_ms, candidate_ms=candidate_ms, outcome=routed.reason,
            accepted=int(accepted), changed_transcript=int(baseline.selected.text != routed.result.selected.text),
            candidate_readings=len(routed.candidates), candidate_ocr_calls=routed.ocr_calls,
        ))
        if (index + 1) % 8 == 0:
            print(f"Rescue OCR: {index + 1} photographs", flush=True)
    return scores, timings


def summarize_ocr(scores):
    for group, subset in photo_groups(scores):
        for method in ("baseline", "rescue"):
            rows = [row for row in subset if row["method"] == method]
            chars = sum(row["chars"] for row in rows)
            edits = sum(row["edits"] for row in rows)
            yield dict(group=group, method=method, photographs=len(rows), chars=chars, edits=edits, cer=edits / chars,
                       exact=sum(row["exact"] for row in rows), empty=sum(row["empty"] for row in rows),
                       review=sum(row["needs_review"] for row in rows))


def summarize_latency(timings):
    for group, rows in photo_groups(timings):
        for method in ("full_auto", "baseline_roi", "rescue_roi", "extra_roi", "candidate"):
            elapsed = [row[f"{method}_ms"] for row in rows]
            yield dict(group=group, method=method, photographs=len(elapsed), mean_ms=fmean(elapsed),
                       median_ms=median(elapsed), p95_ms=float(np.percentile(elapsed, 95)))


def analyze_pairs(scores, timings):
    scores_by_photo = {(row["scene"], row["method"]): row for row in scores}
    if len(scores_by_photo) != len(timings) * 2:
        raise ValueError("Expected two OCR results for every timed photograph")
    paired_ocr, paired_latency = [], []
    for group, records in photo_groups(timings):
        pairs = [(scores_by_photo[row["scene"], "baseline"], scores_by_photo[row["scene"], "rescue"])
                 for row in records]
        edits = np.asarray([after["edits"] - before["edits"] for before, after in pairs])
        chars = np.asarray([before["chars"] for before, _ in pairs])
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = rng.integers(0, len(records), size=(BOOTSTRAP_DRAWS, len(records)))
        low, high = np.percentile(100 * edits[draws].sum(axis=1) / chars[draws].sum(axis=1), (2.5, 97.5))
        paired_ocr.append(dict(
            group=group, photographs=len(records), edits_delta=int(edits.sum()),
            cer_delta_pp=float(100 * edits.sum() / chars.sum()), ci95_low_pp=float(low), ci95_high_pp=float(high),
            improved=int(np.count_nonzero(edits < 0)), worsened=int(np.count_nonzero(edits > 0)),
            tied=int(np.count_nonzero(edits == 0)), accepted=sum(row["accepted"] for row in records),
            changed_transcript=sum(row["changed_transcript"] for row in records),
            false_replacements=sum(record["accepted"] and after["edits"] > before["edits"]
                                   for record, (before, after) in zip(records, pairs)),
            exact_became_wrong=sum(before["exact"] and not after["exact"] for before, after in pairs),
            wrong_became_exact=sum(not before["exact"] and after["exact"] for before, after in pairs),
            empty_became_read=sum(before["empty"] and not after["empty"] for before, after in pairs),
            empty_became_exact=sum(before["empty"] and after["exact"] for before, after in pairs),
        ))
        baseline = np.asarray([row["baseline_roi_ms"] for row in records])
        delta = np.asarray([row["extra_roi_ms"] for row in records])
        low, high = np.percentile(delta[draws].mean(axis=1), (2.5, 97.5))
        percent_low, percent_high = np.percentile(
            100 * delta[draws].mean(axis=1) / baseline[draws].mean(axis=1), (2.5, 97.5),
        )
        paired_latency.append(dict(
            group=group, photographs=len(records), mean_delta_ms=float(delta.mean()),
            median_delta_ms=float(np.median(delta)), ci95_low_ms=float(low), ci95_high_ms=float(high),
            mean_delta_percent=float(100 * delta.mean() / baseline.mean()),
            ci95_low_percent=float(percent_low), ci95_high_percent=float(percent_high),
        ))
    return paired_ocr, paired_latency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-edge", type=int, default=800)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tesseract", type=Path)
    parser.add_argument("--tessdata", type=Path)
    args = parser.parse_args()
    if args.max_edge < 32:
        parser.error("--max-edge must be at least 32")
    if args.repeats < 2 or args.repeats % 2:
        parser.error("--repeats must be even and at least 2")
    engine = resolve_engine(args.tesseract, args.tessdata, "eng")
    if engine.tessdata is None or digest(engine.tessdata / "eng.traineddata") != MODEL_SHA256:
        parser.error("Use the project's frozen eng.traineddata for paired OCR")

    project = Path(__file__).resolve().parent
    hashes = {file: digest(project / file) for file in SOURCES}
    manifest_hash = digest(args.manifest)
    params = resolve_parameters("auto")
    fixture, roi = make_fixture()
    for index, image in enumerate((fixture, np.full_like(fixture, 0.06))):
        warm = enhance_run(image, params, Path(f"warm-fixture-{index}.png"))
        compare_roi(warm, roi, engine, index, 2)
    scores, timings = evaluate(samples(args.root, args.manifest, args.max_edge, labels_path=None),
                               params, engine, args.repeats)
    if hashes != {file: digest(project / file) for file in SOURCES} or manifest_hash != digest(args.manifest):
        raise ValueError("The frozen benchmark code or input manifest changed during the run")
    paired_ocr, paired_latency = analyze_pairs(scores, timings)
    outcomes = Counter(row["outcome"] for row in timings)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("ocr_per_photo.csv", scores), ("ocr_summary.csv", list(summarize_ocr(scores))), ("ocr_paired.csv", paired_ocr),
        ("runtime_per_photo.csv", timings), ("runtime_summary.csv", list(summarize_latency(timings))),
        ("runtime_paired.csv", paired_latency),
        ("outcomes.csv", [dict(outcome=outcome, photographs=count) for outcome, count in sorted(outcomes.items())]),
    ):
        write_csv(args.output / filename, rows)
    version = subprocess.check_output([str(engine.executable), "--version"], timeout=10).decode().splitlines()[0]
    metadata = dict(
        dataset="TextOCR v0.1 validation, source-photo holdout", photographs=len(timings),
        manifest_sha256=manifest_hash, annotation_sha256=ANNOTATIONS_HASH, source_sha256=hashes,
        auto_parameters=params, max_edge=args.max_edge, repeats=args.repeats,
        timing="warmed ROI routes alternated per photograph and repeat; excludes I/O, resizing and full auto",
        full_auto_timing="one fresh full-frame automatic enhancement per photograph, outside ROI timings",
        trigger_confidence=MIN_OCR_CONFIDENCE, acceptance_confidence=MIN_RESCUE_CONFIDENCE,
        false_replacement="an accepted transcript whose edit distance to the reference increased",
        bootstrap=dict(unit="source photograph", seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS),
        system=platform.system(), cpu=platform.processor(), python=platform.python_version(), numpy=np.__version__,
        pillow=pillow_version, tesseract=version, tesseract_sha256=digest(engine.executable),
        model_sha256=MODEL_SHA256, openblas_threads=1, numba_threads=1, ocr_threads=1, ocr_oem=1, ocr_psm=7,
    )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
