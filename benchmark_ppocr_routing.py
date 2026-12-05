"""Calibrate PP-OCR routing on development photos and evaluate the frozen route."""

import argparse
import json
import os
import platform
import subprocess
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

from algorithms import resolve_parameters
from algorithms.color import to_uint8
from benchmark_mill_ocr import MODEL_SHA256, digest, edit_distance, write_csv
from benchmark_stroke_gate import samples
from benchmark_stroke_roi import enhance_run, make_fixture, score_reading
from benchmark_text_rescue import analyze_pairs, summarize_latency, summarize_ocr
from prepare_extended_textocr import ANNOTATIONS_HASH, ROOT
from text_recognition import MIN_OCR_CONFIDENCE, PPOCRPolicy, _agreement_key, read_text_region, resolve_engine, text_key


THRESHOLDS = (50, 60, 70, 75, 80, 85, 90, 95, 97, 99, 101)
INPUTS = ("raw", "enhanced", "agree")
LEGACY_POLICY = PPOCRPolicy("raw", 60, 60)
PROJECT = Path(__file__).resolve().parent
DEV_MANIFEST = PROJECT / "results/text-rescue/holdout/manifest.csv"
SOURCES = (
    "text_recognition.py", "processing.py", "ppocr_recognition.py", "algorithms/text_views.py",
    "benchmark_ppocr_routing.py", "benchmark_stroke_roi.py", "benchmark_stroke_gate.py",
    "benchmark_text_rescue.py", "algorithms/fusion.py", "algorithms/adaptive.py",
)


def needs_fallback(reading):
    return not text_key(reading.text) or not reading.confidence >= MIN_OCR_CONFIDENCE


def edit_count(reference, reading):
    return edit_distance(reference, text_key(reading.text))


def candidate_metrics(source, reading, reference, baseline):
    key = text_key(reading.text)
    return {
        f"{source}_eligible": int(len(key) >= 2 and _agreement_key(reading.text) != _agreement_key(baseline.text)),
        f"{source}_confidence": reading.confidence,
        f"{source}_edits": edit_count(reference, reading),
        f"{source}_exact": int(key == reference),
        f"{source}_candidate_ms": 1000 * reading.seconds,
    }


def development(data, params, engine, recognizer):
    from text_recognition import read_ppocr_candidate

    rows = []
    for index, (record, label, original, roi) in enumerate(data, 1):
        run = enhance_run(original, params, Path(record["image_id"] + ".jpg"))
        baseline = read_text_region(run.original[roi], run.output[roi], engine).selected
        reference = text_key(label)
        baseline_key = text_key(baseline.text)
        triggered = needs_fallback(baseline)
        row = dict(scene=record["image_id"], annotation_id=record["id"], chars=len(reference),
                   baseline_confidence=baseline.confidence, baseline_empty=int(not baseline_key),
                   baseline_edits=edit_count(reference, baseline), baseline_exact=int(reference == baseline_key),
                   triggered=int(triggered))
        if triggered:
            raw = read_ppocr_candidate(run.original[roi], recognizer, "raw")
            enhanced = read_ppocr_candidate(run.output[roi], recognizer, "enhanced")
            row.update(candidate_metrics("raw", raw, reference, baseline))
            row.update(candidate_metrics("enhanced", enhanced, reference, baseline))
            distinct = not np.array_equal(to_uint8(run.original[roi]), to_uint8(run.output[roi]))
            agreeable = _agreement_key(raw.text) == _agreement_key(enhanced.text)
            row.update(candidate_metrics("agree", raw, reference, baseline))
            row["agree_eligible"] = int(distinct and agreeable and row["raw_eligible"] and row["enhanced_eligible"])
            row["agree_confidence"] = min(raw.confidence, enhanced.confidence)
            row["agree_candidate_ms"] = 1000 * (raw.seconds + enhanced.seconds)
            row["distinct_raw_enhanced"] = int(distinct)
        else:
            for source in INPUTS:
                row.update({f"{source}_{key}": "" for key in ("eligible", "confidence", "edits", "exact", "candidate_ms")})
            row["distinct_raw_enhanced"] = ""
        rows.append(row)
        if index % 8 == 0:
            print(f"PP-OCR development: {index} photographs", flush=True)
    return rows


def threshold_grid(rows):
    n = len(rows)
    chars = sum(row["chars"] for row in rows)
    baseline_edits = sum(row["baseline_edits"] for row in rows)
    baseline_exact = sum(row["baseline_exact"] for row in rows)
    triggered_rows = [row for row in rows if row["triggered"]]
    trigger_empty = sum(row["baseline_empty"] for row in triggered_rows)
    for mode, blank, replace in product(INPUTS, THRESHOLDS, THRESHOLDS):
        selected = [
            row for row in triggered_rows
            if row[f"{mode}_eligible"] and row[f"{mode}_confidence"] >= (blank if row["baseline_empty"] else replace)
        ]
        delta = [row[f"{mode}_edits"] - row["baseline_edits"] for row in selected]
        edits = baseline_edits + sum(delta)
        exact = baseline_exact + sum(row[f"{mode}_exact"] - row["baseline_exact"] for row in selected)
        calls = (trigger_empty if blank <= 100 else 0)
        calls += (len(triggered_rows) - trigger_empty if replace <= 100 else 0)
        yield dict(
            input_mode=mode, blank_confidence=blank, replacement_confidence=replace,
            photographs=n, chars=chars, triggered=len(triggered_rows), trigger_empty=trigger_empty,
            accepted=len(selected), filled_empty=sum(row["baseline_empty"] for row in selected),
            improved=sum(d < 0 for d in delta), worsened=sum(d > 0 for d in delta),
            exact_became_wrong=sum(row["baseline_exact"] and not row[f"{mode}_exact"] for row in selected),
            ppocr_calls=calls * (2 if mode == "agree" else 1),
            baseline_edits=baseline_edits, edits=edits, cer=edits / chars, exact=exact,
            delta_pp=100 * sum(delta) / chars,
        )


def verify_route(run, baseline, routed):
    first = baseline.selected
    copied = routed.baseline.selected
    if (first.text, first.view, first.confidence, baseline.needs_review) != (
        copied.text, copied.view, copied.confidence, routed.baseline.needs_review,
    ):
        raise ValueError(f"Routing changed the original OCR baseline: {run.source.name}")
    triggered = needs_fallback(first)
    accepted = routed.result is not routed.baseline
    if not triggered and (routed.candidates or routed.candidate_seconds or routed.ocr_calls or accepted):
        raise ValueError(f"The high-confidence path triggered added OCR: {run.source.name}")
    return triggered, accepted


def compare_roi(run, roi, engine, recognizer, index, repeats):
    from processing import read_run_text_region

    routes = (
        ("baseline", lambda: read_text_region(run.original[roi], run.output[roi], engine)),
        ("rescue", lambda: read_run_text_region(run, roi, engine, ppocr=recognizer, policy=LEGACY_POLICY)),
    )
    times = {name: [] for name, _ in routes}
    candidate_times = []
    previous = None
    for repeat in range(repeats):
        reports = {}
        order = routes if (index + repeat) % 2 == 0 else routes[::-1]
        for name, function in order:
            start = perf_counter()
            reports[name] = function()
            times[name].append((perf_counter() - start) * 1000)
        baseline, routed = reports["baseline"], reports["rescue"]
        triggered, accepted = verify_route(run, baseline, routed)
        signature = (baseline.selected.text, baseline.selected.confidence, routed.result.selected.text,
                     routed.result.needs_review, routed.reason, accepted, routed.ocr_calls,
                     tuple((r.view, r.text, r.confidence) for r in routed.candidates))
        if previous is not None and signature != previous:
            raise ValueError(f"Repeat OCR produced an inconsistent result: {run.source.name}")
        previous = signature
        candidate_times.append(routed.candidate_seconds * 1000)
    return baseline, routed, triggered, accepted, median(times["baseline"]), median(times["rescue"]), median(candidate_times)


def holdout(data, params, engine, recognizer, repeats):
    scores, timings = [], []
    for index, (record, label, original, roi) in enumerate(data):
        run = enhance_run(original, params, Path(record["image_id"] + ".jpg"))
        baseline, routed, triggered, accepted, before_ms, after_ms, candidate_ms = compare_roi(
            run, roi, engine, recognizer, index, repeats,
        )
        identity = dict(scene=record["image_id"], annotation_id=record["id"], triggered=int(triggered))
        for method, result in (("baseline", baseline), ("rescue", routed.result)):
            result_row = score_reading(identity, method, "selection", label, result.selected, int(result.needs_review))
            result_row["confidence"] = result.selected.confidence
            scores.append(result_row)
        timings.append(dict(
            **identity, full_auto_ms=run.seconds * 1000, baseline_roi_ms=before_ms, rescue_roi_ms=after_ms,
            extra_roi_ms=after_ms - before_ms, candidate_ms=candidate_ms, outcome=routed.reason,
            accepted=int(accepted), changed_transcript=int(baseline.selected.text != routed.result.selected.text),
            candidate_readings=len(routed.candidates), candidate_ocr_calls=routed.ocr_calls,
        ))
        if (index + 1) % 8 == 0:
            print(f"PP-OCR holdout: {index + 1} photographs", flush=True)
    return scores, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "holdout"), required=True)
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
    if (args.phase == "development") != (digest(args.manifest) == digest(DEV_MANIFEST)):
        parser.error("Development must use the previously evaluated freeze, and holdout must exclude it")
    engine = resolve_engine(args.tesseract, args.tessdata, "eng")
    if engine.tessdata is None or digest(engine.tessdata / "eng.traineddata") != MODEL_SHA256:
        parser.error("Use the project's frozen eng.traineddata for paired OCR")
    from ppocr_recognition import CONFIG_SHA256, MODEL_REVISION, MODEL_SHA256 as PP_MODEL_SHA256, MODEL_SOURCE, default_ppocr

    recognizer = default_ppocr()
    if recognizer is None:
        parser.error("Set up the local PP-OCR model before benchmarking")
    hashes = {file: digest(PROJECT / file) for file in SOURCES}
    manifest_hash = digest(args.manifest)
    params = resolve_parameters("auto")
    fixture, roi = make_fixture()
    warm = enhance_run(fixture, params, Path("warm-fixture.png"))
    read_text_region(warm.original[roi], warm.output[roi], engine)
    recognizer(warm.original[roi])
    recognizer(warm.output[roi])
    data = samples(args.root, args.manifest, args.max_edge, labels_path=None)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "development":
        rows = development(data, params, engine, recognizer)
        ranked = sorted(threshold_grid(rows), key=lambda row: (
            row["exact_became_wrong"], row["edits"], row["worsened"], row["ppocr_calls"],
            -row["replacement_confidence"], -row["blank_confidence"], row["input_mode"],
        ))
        write_csv(args.output / "development_per_photo.csv", rows)
        write_csv(args.output / "policy_grid.csv", ranked)
        details = dict(photographs=len(rows), threshold_grid=THRESHOLDS, development_rank_inputs=INPUTS)
    else:
        compare_roi(warm, roi, engine, recognizer, 0, args.repeats)
        scores, timings = holdout(data, params, engine, recognizer, args.repeats)
        paired_ocr, paired_latency = analyze_pairs(scores, timings)
        outcomes = Counter(row["outcome"] for row in timings)
        for filename, rows in (
            ("ocr_per_photo.csv", scores), ("ocr_summary.csv", list(summarize_ocr(scores))), ("ocr_paired.csv", paired_ocr),
            ("runtime_per_photo.csv", timings), ("runtime_summary.csv", list(summarize_latency(timings))),
            ("runtime_paired.csv", paired_latency),
            ("outcomes.csv", [dict(outcome=k, photographs=v) for k, v in sorted(outcomes.items())]),
        ):
            write_csv(args.output / filename, rows)
        details = dict(photographs=len(timings), policy=asdict(LEGACY_POLICY),
                       repeats=args.repeats, timing="warmed PP-OCR CPU session; balanced ROI order; no I/O or full enhancement")
    if hashes != {file: digest(PROJECT / file) for file in SOURCES} or manifest_hash != digest(args.manifest):
        raise ValueError("The benchmark code or input manifest changed during the run")

    version = subprocess.check_output([str(engine.executable), "--version"], timeout=10).decode().splitlines()[0]
    metadata = dict(
        phase=args.phase, dataset="TextOCR v0.1 validation, source-photo freeze",
        manifest_sha256=manifest_hash, annotation_sha256=ANNOTATIONS_HASH, source_sha256=hashes,
        max_edge=args.max_edge, auto_parameters=params, trigger_confidence=MIN_OCR_CONFIDENCE,
        system=platform.system(), cpu=platform.processor(), python=platform.python_version(), numpy=np.__version__,
        tesseract=version, tesseract_sha256=digest(engine.executable), tesseract_model_sha256=MODEL_SHA256,
        ppocr_source=MODEL_SOURCE, ppocr_revision=MODEL_REVISION,
        ppocr_model_sha256=PP_MODEL_SHA256, ppocr_config_sha256=CONFIG_SHA256,
        onnxruntime=__import__("onnxruntime").__version__, ocr_language="eng", ocr_oem=1, ocr_psm=7, **details,
    )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
