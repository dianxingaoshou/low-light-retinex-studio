"""Tune and evaluate the PP-OCR guard on separate, frozen source photographs."""

import argparse
import json
import os
import platform
import subprocess
from collections import Counter
from dataclasses import asdict
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np

from algorithms import resolve_parameters
from benchmark_mill_ocr import MODEL_SHA256, digest, read_csv, write_csv
from benchmark_ppocr_routing import edit_count, needs_fallback, verify_route
from benchmark_stroke_gate import samples
from benchmark_stroke_roi import enhance_run, make_fixture
from benchmark_text_rescue import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
from prepare_extended_textocr import ANNOTATIONS_HASH, ROOT
from text_recognition import (
    GUARDED_PPOCR_POLICY, MIN_OCR_CONFIDENCE, PPOCRPolicy, PPOCRReplacementGuard, _agreement_key,
    ppocr_replacement_difference, read_ppocr_candidate, read_text_region, resolve_engine, text_key,
)


PROJECT = Path(__file__).resolve().parent
DEV_MANIFESTS = {
    "text-rescue": PROJECT / "results/text-rescue/holdout/manifest.csv",
    "ppocr-routing": PROJECT / "results/ppocr-routing/holdout/manifest.csv",
}
LEGACY_POLICY = PPOCRPolicy("raw", 60, 60)
BLANK_ONLY_POLICY = PPOCRPolicy("raw", 60, 101)
TESSERACT_SHA256 = "babb405f4366b480d02cd8ff2bac8d497170f6c1711ce6f3d5d8bf0fb7fa6ed9"
GRID = {
    "tesseract_max": (25, 35, 45, 50, 55, 60),
    "replacement_confidence": (60, 75, 80, 85, 90, 95),
    "max_edit_fraction": (1 / 3, 1 / 2, 2 / 3, 1),
    "single_edit_tesseract_max": (-1, 10, 20, 30),
}
SOURCES = (
    "benchmark_ppocr_guard.py", "benchmark_ppocr_routing.py", "benchmark_mill_ocr.py",
    "benchmark_text_rescue.py", "benchmark_stroke_gate.py", "benchmark_stroke_roi.py",
    "prepare_extended_textocr.py", "text_recognition.py", "ppocr_recognition.py", "processing.py",
    "algorithms/__init__.py", "algorithms/fusion.py", "algorithms/adaptive.py", "algorithms/text_views.py",
    "algorithms/exposure_correction.py", "algorithms/regional_denoise.py",
    "algorithms/weights/exposure_cnn.npz", "algorithms/weights/regional_denoise.npz",
    "algorithms/weights/exposure_constraints.json",
)


CANDIDATE_FIELDS = (
    "candidate_eligible", "candidate_confidence", "candidate_chars", "candidate_reference_edits",
    "candidate_exact", "candidate_edits_from_baseline", "candidate_edit_fraction", "candidate_single_substitution",
)


def candidate_metrics(baseline, candidate, reference):
    if candidate is None:
        return dict.fromkeys(CANDIDATE_FIELDS, "")
    baseline_key = text_key(baseline.text)
    candidate_key = text_key(candidate.text)
    edits, fraction = ppocr_replacement_difference(baseline.text, candidate.text)
    return dict(
        candidate_eligible=int(len(candidate_key) >= 2 and _agreement_key(baseline.text) != _agreement_key(candidate.text)),
        candidate_confidence=candidate.confidence,
        candidate_chars=len(candidate_key),
        candidate_reference_edits=edit_count(reference, candidate),
        candidate_exact=int(reference == candidate_key),
        candidate_edits_from_baseline=edits, candidate_edit_fraction=fraction,
        candidate_single_substitution=int(edits == 1 and len(baseline_key) == len(candidate_key)),
    )


def reference_metrics(baseline, candidate, reference):
    key = text_key(baseline.text)
    return dict(
        chars=len(reference), baseline_confidence=baseline.confidence, baseline_chars=len(key),
        baseline_empty=int(not key), baseline_edits=edit_count(reference, baseline),
        baseline_exact=int(reference == key), triggered=int(needs_fallback(baseline)),
        **candidate_metrics(baseline, candidate, reference),
    )


def development(root, max_edge, params, engine, recognizer):
    rows = []
    for cohort, manifest in DEV_MANIFESTS.items():
        for index, (record, label, original, roi) in enumerate(samples(root, manifest, max_edge, labels_path=None), 1):
            run = enhance_run(original, params, Path(record["image_id"] + ".jpg"))
            baseline = read_text_region(run.original[roi], run.output[roi], engine).selected
            candidate = read_ppocr_candidate(run.original[roi], recognizer, "raw") if needs_fallback(baseline) else None
            rows.append(dict(
                cohort=cohort, scene=record["image_id"], annotation_id=record["id"],
                **reference_metrics(baseline, candidate, text_key(label)),
            ))
            if index % 8 == 0:
                print(f"Development {cohort}: {index} photographs", flush=True)
    return rows


def proposals():
    yield "legacy", LEGACY_POLICY
    yield "blank_only", BLANK_ONLY_POLICY
    for tesseract, ppocr, fraction in product(GRID["tesseract_max"], GRID["replacement_confidence"], GRID["max_edit_fraction"]):
        caps = tuple(cap for cap in GRID["single_edit_tesseract_max"] if cap < tesseract) + (tesseract,)
        for cap in caps:
            yield "guarded", PPOCRPolicy("raw", 60, ppocr, PPOCRReplacementGuard(tesseract, cap, fraction))


def decisions(row, policy):
    """Apply each numeric policy to saved development evidence without any transcriptions."""
    if not row["triggered"]:
        return False, False
    guard = None if row["baseline_empty"] else policy.replacement_guard
    threshold = policy.blank_confidence if row["baseline_empty"] else policy.replacement_confidence
    first_score = row["baseline_confidence"]
    if threshold > 100 or (guard and not guard.allows_tesseract_score(first_score)):
        return False, False
    score = row["candidate_confidence"]
    if not row["candidate_eligible"] or not isfinite(score) or score < threshold:
        return True, False
    if guard and (not row["candidate_edits_from_baseline"]
                  or row["candidate_edit_fraction"] > guard.max_edit_fraction
                  or (row["candidate_edits_from_baseline"] == 1 and first_score > guard.single_edit_tesseract_max)):
        return True, False
    return True, True


def aggregate_development(rows, policy):
    chars = sum(row["chars"] for row in rows)
    baseline_edits = sum(row["baseline_edits"] for row in rows)
    baseline_exact = sum(row["baseline_exact"] for row in rows)
    calls = 0
    accepted = []
    for row in rows:
        called, adopted = decisions(row, policy)
        calls += called
        if adopted:
            accepted.append(row)
    deltas = [row["candidate_reference_edits"] - row["baseline_edits"] for row in accepted]
    edits = baseline_edits + sum(deltas)
    return dict(
        photographs=len(rows), chars=chars, baseline_edits=baseline_edits, edits=edits, cer=edits / chars,
        baseline_exact=baseline_exact,
        exact=baseline_exact + sum(row["candidate_exact"] - row["baseline_exact"] for row in accepted),
        ppocr_calls=calls, accepted=len(accepted), blank_filled=sum(row["baseline_empty"] for row in accepted),
        improved=sum(delta < 0 for delta in deltas), worsened=sum(delta > 0 for delta in deltas),
        exact_became_wrong=sum(row["baseline_exact"] and not row["candidate_exact"] for row in accepted),
    )


def describe_policy(kind, policy):
    guard = policy.replacement_guard
    return dict(
        kind=kind, input_mode=policy.input_mode, blank_confidence=policy.blank_confidence,
        replacement_confidence=policy.replacement_confidence, tesseract_max=guard.tesseract_max if guard else "",
        single_edit_tesseract_max=guard.single_edit_tesseract_max if guard else "",
        max_edit_fraction=guard.max_edit_fraction if guard else "",
    )


def rank_key(result):
    summary, policy = result
    guard = policy.replacement_guard or PPOCRReplacementGuard(70, 70, 1.0)
    return (
        summary["exact_became_wrong"], summary["edits"], summary["worsened"], summary["ppocr_calls"],
        guard.max_edit_fraction, guard.tesseract_max, guard.single_edit_tesseract_max, -policy.replacement_confidence,
    )


def rank_development(rows, output):
    ranked = sorted(
        ((dict(**describe_policy(kind, policy), **aggregate_development(rows, policy)), policy)
         for kind, policy in proposals()),
        key=rank_key,
    )
    best_summary, best_policy = ranked[0]
    write_csv(output / "policy_grid.csv", [dict(rank=index, **summary) for index, (summary, _) in enumerate(ranked, 1)])
    groups = {
        **{cohort: [row for row in rows if row["cohort"] == cohort] for cohort in DEV_MANIFESTS},
        "all": rows, "blank": [row for row in rows if row["baseline_empty"]],
        "weak_nonempty": [row for row in rows if row["triggered"] and not row["baseline_empty"]],
    }
    write_csv(output / "development_summary.csv", [
        dict(group=group, kind=kind, **aggregate_development(subset, policy))
        for group, subset in groups.items() if subset
        for kind, policy in (("legacy", LEGACY_POLICY), ("blank_only", BLANK_ONLY_POLICY), ("selected", best_policy))
    ])
    selection = dict(
        policy=asdict(best_policy), development_summary=best_summary, grid_size=len(ranked), grid=GRID,
        objective=[
            "minimum exact-to-wrong changes", "minimum character edits", "minimum worsened photographs",
            "minimum PP-OCR calls", "smaller maximum edit fraction", "lower Tesseract score cap",
            "lower single-edit Tesseract score cap", "higher PP-OCR replacement score floor",
        ],
        development_per_photo_sha256=digest(output / "development_per_photo.csv"),
        policy_grid_sha256=digest(output / "policy_grid.csv"),
    )
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection["development_summary"], indent=2), flush=True)


def load_development(output):
    integer_fields = {
        "chars", "baseline_chars", "baseline_empty", "baseline_edits", "baseline_exact", "triggered",
        "candidate_eligible", "candidate_chars", "candidate_reference_edits", "candidate_exact",
        "candidate_edits_from_baseline", "candidate_single_substitution",
    }
    float_fields = {"baseline_confidence", "candidate_confidence", "candidate_edit_fraction"}
    rows = read_csv(output / "development_per_photo.csv")
    for row in rows:
        for name in integer_fields:
            if row[name] != "":
                row[name] = int(row[name])
        for name in float_fields:
            if row[name] != "":
                row[name] = float(row[name])
    if len(rows) != 192 or len({row["scene"] for row in rows}) != len(rows):
        raise ValueError("Development must include two disjoint 96-photograph cohorts")
    metadata = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if metadata["manifests_sha256"] != {cohort: digest(path) for cohort, path in DEV_MANIFESTS.items()}:
        raise ValueError("Development benchmark evidence does not match the frozen manifests")
    return rows


def reading_signature(reading):
    return reading.view, reading.text, reading.confidence, reading.distinct


def route_signature(route):
    return (
        tuple(reading_signature(reading) for reading in route.baseline.readings),
        reading_signature(route.baseline.selected), route.baseline.needs_review,
        reading_signature(route.result.selected), route.result.needs_review,
        route.reason, route.ocr_calls, tuple(reading_signature(reading) for reading in route.candidates),
    )


def compare_roi(run, roi, engine, recognizer, index, repeats):
    from processing import read_run_text_region

    routes = (
        ("legacy", lambda: read_run_text_region(run, roi, engine, ppocr=recognizer, policy=LEGACY_POLICY)),
        ("guarded", lambda: read_run_text_region(run, roi, engine, ppocr=recognizer, policy=GUARDED_PPOCR_POLICY)),
    )
    times = {name: [] for name, _ in routes}
    candidates = {name: [] for name, _ in routes}
    previous = None
    for repeat in range(repeats):
        reports = {}
        order = routes if (index + repeat) % 2 == 0 else routes[::-1]
        for name, recognize in order:
            start = perf_counter()
            route = reports[name] = recognize()
            times[name].append((perf_counter() - start) * 1000)
            candidates[name].append(1000 * route.candidate_seconds)
        signatures = {name: route_signature(route) for name, route in reports.items()}
        if previous is not None and signatures != previous:
            raise ValueError(f"Repeated ROI reads changed OCR results: {run.source.name}")
        previous = signatures

    return reports, dict(
        full_auto_ms=run.seconds * 1000,
        **{f"{name}_roi_ms": median(values) for name, values in times.items()},
        **{f"{name}_candidate_ms": median(values) for name, values in candidates.items()},
    )


def verify_candidates(run, legacy, guarded, metrics, policy):
    for route, method_policy in ((legacy, LEGACY_POLICY), (guarded, policy)):
        _, accepted = verify_route(run, legacy.baseline, route)
        called, expected_accepted = decisions(metrics, method_policy)
        if route.ocr_calls != int(called) or len(route.candidates) != int(called) or accepted != expected_accepted:
            raise ValueError(f"Measured OCR disagrees with its policy: {run.source.name}")
        if not accepted and route.result is not route.baseline:
            raise ValueError(f"Rejected OCR candidate did not preserve Tesseract: {run.source.name}")
    if guarded.candidates and reading_signature(legacy.candidates[0]) != reading_signature(guarded.candidates[0]):
        raise ValueError(f"Paired engines yielded different PP-OCR evidence: {run.source.name}")
    if metrics["baseline_empty"] and route_signature(legacy) != route_signature(guarded):
        raise ValueError(f"The guard changed blank-result rescue: {run.source.name}")


def holdout(data, params, engine, recognizer, repeats, policy):
    scores, timings = [], []
    for index, (record, label, original, roi) in enumerate(data):
        run = enhance_run(original, params, Path(record["image_id"] + ".jpg"))
        routes, timing = compare_roi(run, roi, engine, recognizer, index, repeats)
        legacy, guarded = routes["legacy"], routes["guarded"]
        reference = text_key(label)
        candidate = legacy.candidates[0] if legacy.candidates else None
        metrics = reference_metrics(legacy.baseline.selected, candidate, reference)
        verify_candidates(run, legacy, guarded, metrics, policy)
        identity = dict(scene=record["image_id"], annotation_id=record["id"])
        score = dict(**identity, **metrics)
        for name, route in routes.items():
            chosen = route.result.selected
            edits = edit_count(reference, chosen)
            accepted = route.result is not route.baseline
            score.update({
                f"{name}_edits": edits,
                f"{name}_exact": int(text_key(chosen.text) == reference),
                f"{name}_empty": int(not text_key(chosen.text)),
                f"{name}_review": int(route.result.needs_review),
                f"{name}_accepted": int(accepted),
                f"{name}_false_replacement": int(accepted and edits > metrics["baseline_edits"]),
                f"{name}_outcome": route.reason,
                f"{name}_ppocr_calls": route.ocr_calls,
            })
        scores.append(score)
        timings.append(dict(**identity, **timing, roi_delta_ms=timing["guarded_roi_ms"] - timing["legacy_roi_ms"]))
        if (index + 1) % 8 == 0:
            print(f"Guarded PP-OCR holdout: {index + 1} photographs", flush=True)
    return scores, timings


def photo_groups(scores):
    yield "all", scores
    for name, test in (
        ("triggered", lambda row: row["triggered"]),
        ("weak_nonempty", lambda row: row["triggered"] and not row["baseline_empty"]),
        ("blank", lambda row: row["baseline_empty"]),
        ("not_triggered", lambda row: not row["triggered"]),
    ):
        subset = [row for row in scores if test(row)]
        if subset:
            yield name, subset


def summarize(scores, timings):
    timings_by_scene = {row["scene"]: row for row in timings}
    ocr, latency, pairs, outcomes = [], [], [], []
    for group, subset in photo_groups(scores):
        chars = np.asarray([row["chars"] for row in subset])
        for method in ("baseline", "legacy", "guarded"):
            prefix = f"{method}_"
            edits = sum(row[prefix + "edits"] for row in subset)
            nonbaseline = method != "baseline"
            ocr.append(dict(
                group=group, method=method, photographs=len(subset), chars=int(chars.sum()), edits=edits,
                cer=edits / int(chars.sum()), exact=sum(row[prefix + "exact"] for row in subset),
                empty=sum(row[prefix + "empty"] for row in subset),
                ppocr_calls=sum(row[prefix + "ppocr_calls"] for row in subset) if nonbaseline else 0,
                accepted=sum(row[prefix + "accepted"] for row in subset) if nonbaseline else 0,
                improved_vs_baseline=sum(row[prefix + "edits"] < row["baseline_edits"] for row in subset),
                false_replacements=sum(row[prefix + "false_replacement"] for row in subset) if nonbaseline else 0,
                exact_became_wrong=sum(row["baseline_exact"] and not row[prefix + "exact"] for row in subset),
                blank_filled=sum(row["baseline_empty"] and not row[prefix + "empty"] for row in subset),
                blank_became_exact=sum(row["baseline_empty"] and row[prefix + "exact"] for row in subset),
            ))
            if nonbaseline:
                counts = Counter(row[prefix + "outcome"] for row in subset)
                outcomes.extend(dict(group=group, method=method, outcome=key, photographs=value)
                                for key, value in sorted(counts.items()))
        for method in ("full_auto", "legacy_roi", "guarded_roi", "legacy_candidate", "guarded_candidate"):
            elapsed = [timings_by_scene[row["scene"]][method + "_ms"] for row in subset]
            latency.append(dict(group=group, method=method, photographs=len(subset), mean_ms=fmean(elapsed),
                                median_ms=median(elapsed), p95_ms=float(np.percentile(elapsed, 95))))

        delta_edits = np.asarray([row["guarded_edits"] - row["legacy_edits"] for row in subset])
        delta_ms = np.asarray([timings_by_scene[row["scene"]]["roi_delta_ms"] for row in subset])
        legacy_ms = np.asarray([timings_by_scene[row["scene"]]["legacy_roi_ms"] for row in subset])
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = rng.integers(0, len(subset), size=(BOOTSTRAP_DRAWS, len(subset)))
        cer_ci = np.percentile(100 * delta_edits[draws].sum(axis=1) / chars[draws].sum(axis=1), (2.5, 97.5))
        ms_ci = np.percentile(delta_ms[draws].mean(axis=1), (2.5, 97.5))
        pairs.append(dict(
            group=group, photographs=len(subset), edits_delta=int(delta_edits.sum()),
            cer_delta_pp=float(100 * delta_edits.sum() / chars.sum()),
            cer_ci95_low_pp=float(cer_ci[0]), cer_ci95_high_pp=float(cer_ci[1]),
            improved=int(np.count_nonzero(delta_edits < 0)), worsened=int(np.count_nonzero(delta_edits > 0)),
            tied=int(np.count_nonzero(delta_edits == 0)),
            false_replacements_avoided=sum(row["legacy_false_replacement"] and not row["guarded_false_replacement"]
                                           for row in subset),
            exact_to_wrong_avoided=sum(row["baseline_exact"] and not row["legacy_exact"] and row["guarded_exact"]
                                       for row in subset),
            mean_roi_delta_ms=float(delta_ms.mean()), median_roi_delta_ms=float(np.median(delta_ms)),
            mean_roi_delta_percent=float(100 * delta_ms.mean() / legacy_ms.mean()),
            roi_ci95_low_ms=float(ms_ci[0]), roi_ci95_high_ms=float(ms_ci[1]),
        ))
    return ocr, latency, pairs, outcomes


def repository_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT, stderr=subprocess.DEVNULL, text=True, timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def save_holdout(args, parser, params, engine, recognizer, warm, roi, metadata):
    if args.manifest is None or args.selection is None:
        parser.error("Holdout requires a separate --manifest and frozen development --selection")
    if args.repeats < 2 or args.repeats % 2:
        parser.error("Holdout repeats must be even and at least two")
    selection_hash = digest(args.selection)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if {"character_guard": None, "calibrated_guard": None, **selection["policy"]} != asdict(GUARDED_PPOCR_POLICY):
        parser.error("The guarded policy must match the frozen development selection")
    for filename in ("development_per_photo", "policy_grid"):
        if digest(args.selection.with_name(filename + ".csv")) != selection[filename + "_sha256"]:
            parser.error(f"Frozen development evidence changed: {filename}.csv")
    dev_ids = {row["image_id"] for path in DEV_MANIFESTS.values() for row in read_csv(path)}
    manifest_ids = [row["image_id"] for row in read_csv(args.manifest)]
    if len(manifest_ids) != 96 or len(set(manifest_ids)) != 96 or dev_ids.intersection(manifest_ids):
        parser.error("Use 96 different holdout photographs outside both development cohorts")
    manifest_hash = digest(args.manifest)
    hashes = {name: digest(PROJECT / name) for name in SOURCES}
    revision = repository_revision()
    compare_roi(warm, roi, engine, recognizer, 0, args.repeats)
    scores, timings = holdout(
        samples(args.root, args.manifest, args.max_edge, labels_path=None),
        params, engine, recognizer, args.repeats, GUARDED_PPOCR_POLICY,
    )
    if (manifest_hash != digest(args.manifest) or selection_hash != digest(args.selection)
            or hashes != {name: digest(PROJECT / name) for name in SOURCES}):
        raise ValueError("The frozen benchmark code or inputs changed during measurement")
    ocr, latency, paired, outcomes = summarize(scores, timings)
    for filename, rows in (
        ("ocr_per_photo.csv", scores), ("ocr_summary.csv", ocr), ("runtime_per_photo.csv", timings),
        ("runtime_summary.csv", latency), ("paired.csv", paired), ("outcomes.csv", outcomes),
    ):
        write_csv(args.output / filename, rows)
    metadata.update(
        phase="holdout", photographs=len(scores), manifest_sha256=manifest_hash,
        policy_selection_sha256=selection_hash, source_sha256=hashes, policy=asdict(GUARDED_PPOCR_POLICY),
        git_revision=revision,
        repeats=args.repeats, bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
        timing="warmed CPU sessions; paired ROI wall time with alternating order; full auto and I/O excluded",
    )
    print(json.dumps(ocr[:3] + paired[:1], indent=2), flush=True)


def setup(args, parser):
    from ppocr_recognition import (
        CONFIG_SHA256, MODEL_REVISION, MODEL_SHA256 as PP_MODEL_SHA256, MODEL_SOURCE, default_ppocr,
    )

    if args.max_edge != 800:
        parser.error("Use the frozen 800-pixel maximum edge")
    engine = resolve_engine(args.tesseract, args.tessdata, "eng")
    if engine.tessdata is None or digest(engine.tessdata / "eng.traineddata") != MODEL_SHA256:
        parser.error("Use the project's frozen eng.traineddata")
    if digest(engine.executable) != TESSERACT_SHA256:
        parser.error("Use the project's frozen Tesseract executable")
    recognizer = default_ppocr()
    if recognizer is None:
        parser.error("Set up the local PP-OCR model before benchmarking")

    params = resolve_parameters("auto")
    fixture, roi = make_fixture()
    warm = enhance_run(fixture, params, Path("warm-fixture.png"))
    read_text_region(warm.original[roi], warm.output[roi], engine)
    read_ppocr_candidate(warm.original[roi], recognizer, "raw")
    version = subprocess.check_output([str(engine.executable), "--version"], timeout=10).decode().splitlines()[0]
    metadata = dict(
        dataset="TextOCR v0.1 validation, frozen source photographs",
        annotation_sha256=ANNOTATIONS_HASH, max_edge=args.max_edge, auto_parameters=params,
        trigger_confidence=MIN_OCR_CONFIDENCE, system=platform.system(), cpu=platform.processor(),
        python=platform.python_version(), numpy=np.__version__, tesseract=version,
        tesseract_sha256=TESSERACT_SHA256, tesseract_model_sha256=MODEL_SHA256,
        ppocr_source=MODEL_SOURCE, ppocr_revision=MODEL_REVISION, ppocr_model_sha256=PP_MODEL_SHA256,
        ppocr_config_sha256=CONFIG_SHA256, onnxruntime=__import__("onnxruntime").__version__,
        ocr_language="eng", ocr_oem=1, ocr_psm=7, legacy_policy=asdict(LEGACY_POLICY),
    )
    return params, engine, recognizer, warm, roi, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "rank", "holdout"), required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-edge", type=int, default=800)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tesseract", type=Path)
    parser.add_argument("--tessdata", type=Path)
    args = parser.parse_args()

    if args.phase == "rank":
        rank_development(load_development(args.output), args.output)
        return
    params, engine, recognizer, warm, roi, metadata = setup(args, parser)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "development":
        manifests = {cohort: digest(path) for cohort, path in DEV_MANIFESTS.items()}
        rows = development(args.root, args.max_edge, params, engine, recognizer)
        if len(rows) != len({row["scene"] for row in rows}) or len(rows) != 192:
            raise ValueError("Development must include two disjoint 96-photograph cohorts")
        if manifests != {cohort: digest(path) for cohort, path in DEV_MANIFESTS.items()}:
            raise ValueError("Development input changed during the run")
        write_csv(args.output / "development_per_photo.csv", rows)
        metadata.update(phase="development", photographs=len(rows), manifests_sha256=manifests)
        rank_development(rows, args.output)
    else:
        save_holdout(args, parser, params, engine, recognizer, warm, roi, metadata)
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
