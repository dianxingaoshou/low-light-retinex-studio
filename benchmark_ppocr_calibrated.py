"""Evaluate separate calibrated OCR replacement rules on frozen real photographs."""

import argparse
import json
import os
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

from benchmark_mill_ocr import digest, read_csv, write_csv
from benchmark_ppocr_character import (
    DEV_MANIFESTS as PREVIOUS_DEV_MANIFESTS,
    LEGACY_POLICY,
    MAX_MEAN_LATENCY_INCREASE,
    PROJECT,
    SOURCES as PREVIOUS_SOURCES,
    artifacts_hash,
    character_metrics,
    compare_roi,
    promotion_result,
    write_json,
)
from benchmark_ppocr_guard import (
    decisions as base_decisions,
    reading_signature,
    reference_metrics,
    repository_revision,
    route_signature,
    setup,
    summarize,
)
from benchmark_ppocr_routing import edit_count, verify_route
from benchmark_stroke_gate import samples
from benchmark_stroke_roi import enhance_run
from benchmark_text_rescue import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
from calibrate_text_scores import calibrate_observations, calibration_diagnostics, calibration_domain
from prepare_extended_textocr import ROOT
from text_recognition import (
    PPOCRCalibratedGuard,
    PPOCRCalibratedRule,
    PPOCRDisagreement,
    calibrated_exact_probability,
    text_key,
)


DEV_MANIFESTS = {
    **PREVIOUS_DEV_MANIFESTS,
    "ppocr-character": PROJECT / "results/ppocr-character/holdout/manifest.csv",
}
PREVIOUS_DEV = PROJECT / "results/ppocr-character/dev/development_per_photo.csv"
PREVIOUS_HOLDOUT = PROJECT / "results/ppocr-character/ocr_per_photo.csv"
DEV_EVIDENCE = {
    "prior_development": PREVIOUS_DEV,
    "prior_development_run": PREVIOUS_DEV.with_name("run.json"),
    "prior_development_selection": PREVIOUS_DEV.with_name("selection.json"),
    "prior_holdout": PREVIOUS_HOLDOUT,
    "prior_holdout_run": PREVIOUS_HOLDOUT.with_name("run.json"),
}
HOLDOUT_PHOTOGRAPHS = 96
DEV_PHOTOGRAPHS = len(DEV_MANIFESTS) * HOLDOUT_PHOTOGRAPHS
SOURCES = (
    "benchmark_ppocr_calibrated.py", "calibrate_text_scores.py", "prepare_ppocr_calibrated_holdout.py",
    *PREVIOUS_SOURCES,
)
INT_FIELDS = (
    "chars", "baseline_chars", "baseline_empty", "baseline_edits", "baseline_exact", "triggered",
    "candidate_eligible", "candidate_chars", "candidate_reference_edits", "candidate_exact",
    "candidate_edits_from_baseline", "candidate_single_substitution", "tesseract_votes", "candidate_votes",
)
FLOAT_FIELDS = (
    "baseline_confidence", "candidate_confidence", "candidate_edit_fraction", "disagreement_confidence",
)
EVIDENCE_FIELDS = (
    "scene", "annotation_id", *INT_FIELDS, *FLOAT_FIELDS, "disagreement_kind",
)
MODEL_FIELDS = (
    "dataset", "annotation_sha256", "max_edge", "auto_parameters", "trigger_confidence",
    "tesseract_sha256", "tesseract_model_sha256", "ppocr_revision", "ppocr_model_sha256", "ppocr_config_sha256",
    "onnxruntime", "ocr_language", "ocr_oem", "ocr_psm",
)
GRIDS = {
    "single": {
        "min_ppocr_probability": (0.2, 0.35, 0.5, 0.65),
        "min_probability_gap": (0.1, 0.25, 0.4),
        "max_edit_fraction": (1.0,),
        "local_evidence": ((None, None), (95, 3), (98, 2)),
    },
    "multiple": {
        "min_ppocr_probability": (0.03, 0.1, 0.2, 0.35),
        "min_probability_gap": (-0.25, -0.1, 0.0, 0.1),
        "max_edit_fraction": (0.5, 0.65, 0.8, 1.0),
        "local_evidence": ((None, None),),
    },
}


def load_observations():
    """Reuse fixed-engine development reads and the previous, now-retired holdout."""
    previous_dev_run = json.loads(DEV_EVIDENCE["prior_development_run"].read_text(encoding="utf-8"))
    previous_holdout_run = json.loads(DEV_EVIDENCE["prior_holdout_run"].read_text(encoding="utf-8"))
    previous_selection = json.loads(DEV_EVIDENCE["prior_development_selection"].read_text(encoding="utf-8"))
    if digest(PREVIOUS_DEV) != previous_selection["development_per_photo_sha256"]:
        raise ValueError("The previously frozen development observations changed")
    expected_dev_hashes = artifacts_hash(PREVIOUS_DEV_MANIFESTS)
    if previous_dev_run["manifests_sha256"] != expected_dev_hashes:
        raise ValueError("Previous development evidence refers to different manifests")
    if previous_holdout_run["manifest_sha256"] != digest(DEV_MANIFESTS["ppocr-character"]):
        raise ValueError("Previous holdout evidence refers to a different manifest")
    model = {field: previous_holdout_run[field] for field in MODEL_FIELDS}
    if model != {field: previous_dev_run[field] for field in MODEL_FIELDS}:
        raise ValueError("Development cohorts were OCR-scored with different model settings")
    ancestors = read_csv(PREVIOUS_DEV) + [dict(cohort="ppocr-character", **row) for row in read_csv(PREVIOUS_HOLDOUT)]
    rows = []
    for source in ancestors:
        row = {name: source[name] for name in ("cohort", *EVIDENCE_FIELDS)}
        for fields, convert in ((INT_FIELDS, int), (FLOAT_FIELDS, float)):
            for field in fields:
                if row[field] != "":
                    row[field] = convert(row[field])
        rows.append(row)
    for cohort, path in DEV_MANIFESTS.items():
        actual = {(row["scene"], row["annotation_id"]) for row in rows if row["cohort"] == cohort}
        expected = {(row["image_id"], row["id"]) for row in read_csv(path)}
        if len(actual) != HOLDOUT_PHOTOGRAPHS or actual != expected:
            raise ValueError(f"Development evidence does not match the {cohort} manifest")
    if len(rows) != DEV_PHOTOGRAPHS or len({row["scene"] for row in rows}) != DEV_PHOTOGRAPHS:
        raise ValueError("Development must include four disjoint 96-photograph cohorts")
    return rows, model


def edit_group(row):
    if not row["candidate_eligible"] or row["baseline_empty"]:
        return ""
    edits = row["candidate_edits_from_baseline"]
    if edits == 1:
        return "single"
    return "multiple" if edits > 1 else ""


def summarize_replacements(rows, decisions):
    """Compute raw counts once for each calibrated rule and its matching baseline."""
    chars = sum(row["chars"] for row in rows)
    accepted = [row for row in rows if decisions(row)[1]]
    changes = [row["candidate_reference_edits"] - row["baseline_edits"] for row in accepted]
    edits = sum(row["baseline_edits"] for row in rows) + sum(changes)
    return dict(
        photographs=len(rows), chars=chars, edits=edits, cer=edits / chars,
        accepted=len(accepted), blank_filled=sum(row["baseline_empty"] for row in accepted),
        useful_replacements=sum(delta < 0 for delta in changes), false_replacements=sum(delta > 0 for delta in changes),
        exact_became_wrong=sum(row["baseline_exact"] and not row["candidate_exact"] for row in accepted),
    )


def local_evidence(row):
    if not row["disagreement_kind"]:
        return None
    score = row["disagreement_confidence"]
    return PPOCRDisagreement(
        row["disagreement_kind"], row["tesseract_votes"], row["candidate_votes"], None if score == "" else score,
    )


def replacement_decision(row, guard=None, predictions=None, rule=None):
    called, adopted = base_decisions(row, LEGACY_POLICY)
    if not guard and not rule:
        return called, adopted
    if not edit_group(row) or not called:
        return called, adopted
    if not calibration_domain(row):
        return called, False
    if guard:
        accepted = guard.accepts(
            row["baseline_confidence"], row["candidate_confidence"], row["candidate_edits_from_baseline"],
            row["candidate_edit_fraction"], local_evidence(row),
        )
    else:
        fit = predictions[row["scene"]]
        accepted = rule.accepts(
            fit["tesseract_probability"], fit["ppocr_probability"], row["candidate_edit_fraction"], local_evidence(row),
        )
    return called, accepted


def proposed_rules(group):
    for probability, gap, fraction, (character, votes) in product(*GRIDS[group].values()):
        yield PPOCRCalibratedRule(probability, gap, fraction, character, votes)


def rank_key(metrics, legacy, rule):
    """Prefer no regression on edits and misreplacements, then lower edit count."""
    exact, errors, edits = "exact_became_wrong", "false_replacements", "edits"
    return (
        max(0, metrics[exact] - legacy[exact]),
        max(0, metrics[errors] - legacy[errors]),
        max(0, metrics[edits] - legacy[edits]),
        metrics[edits], metrics[exact], metrics[errors],
        rule.min_character_confidence is not None,
        rule.max_edit_fraction, -rule.min_probability_gap, -rule.min_ppocr_probability,
        rule.min_character_confidence or 0, rule.max_vote_margin or 0,
    )


def select_rules(applicable, predictions, output):
    results, selected = [], {}
    for group in GRIDS:
        subset = [row for row in applicable if edit_group(row) == group]
        legacy = summarize_replacements(subset, replacement_decision)
        trials = []
        for rule in proposed_rules(group):
            metrics = summarize_replacements(
                subset, lambda row: replacement_decision(row, predictions=predictions, rule=rule),
            )
            trials.append((rule, metrics))
        trials.sort(key=lambda trial: rank_key(trial[1], legacy, trial[0]))
        selected[group] = trials[0][0]
        results.extend(
            dict(group=group, method="calibrated", rank=index, **asdict(rule), **metrics)
            for index, (rule, metrics) in enumerate(trials, 1)
        )
        results.append(dict(group=group, method="legacy", rank="", **dict.fromkeys(asdict(trials[0][0]), ""), **legacy))
    write_csv(output / "policy_grid.csv", results)
    return selected


def calibrated_policy_json(policy):
    return json.loads(json.dumps(asdict(policy), allow_nan=False))


def develop(output):
    evidence_hashes = artifacts_hash(DEV_EVIDENCE)
    rows, model = load_observations()
    fits = calibrate_observations(rows)
    applicable = [row for row in rows if calibration_domain(row)]
    selected = select_rules(applicable, fits.out_of_fold, output)
    guard = PPOCRCalibratedGuard(
        fits.curves["tesseract"], fits.curves["ppocr"], selected["single"], selected["multiple"],
        min_ppocr_score=min(row["candidate_confidence"] for row in applicable),
    )
    policy = replace(LEGACY_POLICY, calibrated_guard=guard)
    write_csv(
        output / "development_per_photo.csv",
        [dict(**row, **fits.out_of_fold.get(row["scene"], {
            "tesseract_probability": "", "ppocr_probability": "",
        })) for row in rows],
    )
    write_csv(output / "calibration_metrics.csv", fits.metrics)
    write_csv(output / "calibration_reliability.csv", fits.reliability)
    groups = {"all": rows, **{group: [row for row in applicable if edit_group(row) == group] for group in GRIDS}}
    groups["blank"] = [row for row in rows if row["baseline_empty"]]
    summary = []
    for group, subset in groups.items():
        for name in ("legacy", "calibrated_oof"):
            def decide(row):
                if name == "legacy" or not edit_group(row):
                    return replacement_decision(row)
                return replacement_decision(row, predictions=fits.out_of_fold, rule=selected[edit_group(row)])

            summary.append(dict(group=group, method=name, **summarize_replacements(subset, decide)))
    write_csv(output / "development_summary.csv", summary)
    if evidence_hashes != artifacts_hash(DEV_EVIDENCE):
        raise ValueError("The source OCR observations changed during calibration")
    write_json(output / "selection.json", dict(
        policy=calibrated_policy_json(policy), selection_domain=len(applicable), grids=GRIDS,
        selection_objective=[
            "minimize increases in correct-to-wrong, misreplacements, and total edits in order",
            "minimize total edits, correct-to-wrong, and misreplacements in order",
            "prefer no local constraint, then smaller edit fraction and higher gap and floor on ties",
        ],
        source_observation_sha256=evidence_hashes, dev_manifests_sha256=artifacts_hash(DEV_MANIFESTS),
        development_files_sha256=artifacts_hash({
            name: output / name for name in ("development_per_photo.csv", "policy_grid.csv", "calibration_metrics.csv")
        }),
        promotion_gate=dict(
            accuracy="CER or misreplacements strictly better; neither plus exact-to-wrong can rise",
            same_blank_routes=True, max_mean_roi_latency_increase=MAX_MEAN_LATENCY_INCREASE,
        ),
        ocr_model=model,
    ))
    print(json.dumps(dict(policy=calibrated_policy_json(policy), development_summary=summary), indent=2), flush=True)


def verify_pair(run, legacy, calibrated, row, guard):
    for route, replacement in ((legacy, None), (calibrated, guard)):
        _, accepted = verify_route(run, legacy.baseline, route)
        called, adopted = replacement_decision(row, guard=replacement)
        if route.ocr_calls != int(called) or accepted != adopted:
            raise ValueError(f"Measured route disagrees with the frozen policy on {run.source.name}")
    first_views = tuple(reading_signature(view) for view in legacy.baseline.readings)
    second_views = tuple(reading_signature(view) for view in calibrated.baseline.readings)
    if first_views != second_views:
        raise ValueError(f"Calibration changed the Tesseract views on {run.source.name}")
    first_candidates = tuple(reading_signature(view) for view in legacy.candidates)
    second_candidates = tuple(reading_signature(view) for view in calibrated.candidates)
    if first_candidates != second_candidates:
        raise ValueError(f"Calibration changed PP-OCR line evidence on {run.source.name}")
    if row["baseline_empty"] or not edit_group(row):
        first_selected = reading_signature(legacy.result.selected)
        second_selected = reading_signature(calibrated.result.selected)
        if first_selected != second_selected:
            raise ValueError(f"Calibration changed a blank or formatting-only result on {run.source.name}")
    if row["baseline_empty"] and route_signature(legacy) != route_signature(calibrated):
        raise ValueError(f"Blank-result rescue route changed on {run.source.name}")


def score_probabilities(row, guard):
    if not calibration_domain(row):
        return {}
    return dict(
        tesseract_probability=calibrated_exact_probability(row["baseline_confidence"], guard.tesseract_knots),
        ppocr_probability=calibrated_exact_probability(row["candidate_confidence"], guard.ppocr_knots),
    )


def evaluate_holdout(data, params, engine, recognizer, policy, repeats):
    scores, timings = [], []
    guard = policy.calibrated_guard
    for index, (record, label, original, roi) in enumerate(data):
        run = enhance_run(original, params, Path(record["image_id"] + ".jpg"))
        routes, timing = compare_roi(run, roi, engine, recognizer, policy, index, repeats)
        legacy, calibrated = routes["legacy"], routes["guarded"]
        reference = text_key(label)
        candidate = calibrated.candidates[0] if calibrated.candidates else None
        score = dict(
            scene=record["image_id"], annotation_id=record["id"],
            **reference_metrics(legacy.baseline.selected, candidate, reference),
            **character_metrics(legacy.baseline, candidate),
        )
        verify_pair(run, legacy, calibrated, score, guard)
        score.update(
            edit_group=edit_group(score),
            **(score_probabilities(score, guard) or dict(tesseract_probability="", ppocr_probability="")),
        )
        for name, route in routes.items():
            winner = route.result.selected
            edits = edit_count(reference, winner)
            accepted = route.result is not route.baseline
            score.update({
                f"{name}_edits": edits,
                f"{name}_exact": int(text_key(winner.text) == reference),
                f"{name}_empty": int(not text_key(winner.text)),
                f"{name}_review": int(route.result.needs_review),
                f"{name}_accepted": int(accepted),
                f"{name}_false_replacement": int(accepted and edits > score["baseline_edits"]),
                f"{name}_outcome": route.reason,
                f"{name}_ppocr_calls": route.ocr_calls,
            })
        scores.append(score)
        timings.append(dict(
            scene=score["scene"],
            annotation_id=score["annotation_id"],
            **timing,
            roi_delta_ms=timing["guarded_roi_ms"] - timing["legacy_roi_ms"],
        ))
        if (index + 1) % 8 == 0:
            print(f"Calibrated OCR holdout: {index + 1} photographs", flush=True)
    return scores, timings


def disagreement_summary(scores):
    summary = []
    for group in ("single", "multiple"):
        rows = [row for row in scores if row["edit_group"] == group]
        newly_admitted = [row for row in rows if row["guarded_accepted"] and not row["legacy_accepted"]]
        newly_rejected = [row for row in rows if row["legacy_accepted"] and not row["guarded_accepted"]]
        summary.append(dict(
            group=group, photographs=len(rows), chars=sum(row["chars"] for row in rows),
            legacy_edits=sum(row["legacy_edits"] for row in rows),
            calibrated_edits=sum(row["guarded_edits"] for row in rows),
            legacy_accepted=sum(row["legacy_accepted"] for row in rows),
            calibrated_accepted=sum(row["guarded_accepted"] for row in rows),
            legacy_false_replacements=sum(row["legacy_false_replacement"] for row in rows),
            calibrated_false_replacements=sum(row["guarded_false_replacement"] for row in rows),
            newly_admitted=len(newly_admitted), newly_rejected=len(newly_rejected),
            newly_admitted_below_raw_60=sum(row["candidate_confidence"] < 60 for row in newly_admitted),
            newly_admitted_edit_delta=sum(row["guarded_edits"] - row["legacy_edits"] for row in newly_admitted),
            newly_rejected_edit_delta=sum(row["guarded_edits"] - row["legacy_edits"] for row in newly_rejected),
        ))
    return summary


def verify_holdout_manifest(manifest):
    manifest_hash = digest(manifest)
    selection = json.loads(manifest.with_name("selection.json").read_text(encoding="utf-8"))
    if selection["manifest_sha256"] != manifest_hash:
        raise ValueError("Holdout manifest does not match its frozen selection")
    dev_ids = {row["image_id"] for path in DEV_MANIFESTS.values() for row in read_csv(path)}
    ids = [row["image_id"] for row in read_csv(manifest)]
    if len(ids) != HOLDOUT_PHOTOGRAPHS or len(set(ids)) != HOLDOUT_PHOTOGRAPHS or dev_ids.intersection(ids):
        raise ValueError("Use 96 distinct holdout photographs outside all development cohorts")
    return manifest_hash


def measure_holdout(args, parser):
    from text_recognition import CALIBRATED_PPOCR_POLICY

    selection_hash = digest(args.selection)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if selection["policy"] != calibrated_policy_json(CALIBRATED_PPOCR_POLICY):
        parser.error("The runtime policy must match the frozen calibration and rule selection")
    if selection["promotion_gate"]["max_mean_roi_latency_increase"] != MAX_MEAN_LATENCY_INCREASE:
        parser.error("The benchmark latency gate must match the frozen promotion gate")
    if selection["source_observation_sha256"] != artifacts_hash(DEV_EVIDENCE):
        parser.error("Frozen source observations changed")
    if selection["dev_manifests_sha256"] != artifacts_hash(DEV_MANIFESTS):
        parser.error("Frozen development manifests changed")
    source_artifacts = {name: args.selection.with_name(name) for name in selection["development_files_sha256"]}
    if selection["development_files_sha256"] != artifacts_hash(source_artifacts):
        parser.error("Frozen development diagnostics changed")
    manifest_hash = verify_holdout_manifest(args.manifest)
    params, engine, recognizer, warm, roi, metadata = setup(args, parser)
    if selection["ocr_model"] != {field: metadata[field] for field in MODEL_FIELDS}:
        parser.error("Holdout OCR configuration differs from the development observations")
    source_paths = {name: PROJECT / name for name in SOURCES}
    source_hashes = artifacts_hash(source_paths)
    revision = repository_revision()
    compare_roi(warm, roi, engine, recognizer, CALIBRATED_PPOCR_POLICY, 0, args.repeats)
    scores, timings = evaluate_holdout(
        samples(args.root, args.manifest, args.max_edge, labels_path=None),
        params, engine, recognizer, CALIBRATED_PPOCR_POLICY, args.repeats,
    )
    if (manifest_hash != digest(args.manifest) or selection_hash != digest(args.selection)
            or source_hashes != artifacts_hash(source_paths)):
        raise ValueError("The frozen benchmark code or inputs changed during measurement")

    ocr, latency, paired, outcomes = summarize(scores, timings)
    promotion = promotion_result(ocr, paired)
    disagreements = disagreement_summary(scores)
    held_out_predictions = {
        row["scene"]: score_probabilities(row, CALIBRATED_PPOCR_POLICY.calibrated_guard)
        for row in scores if calibration_domain(row)
    }
    calibration, reliability = calibration_diagnostics(scores, held_out_predictions, method="calibrated_holdout")
    for filename, rows in (
        ("ocr_per_photo.csv", scores), ("ocr_summary.csv", ocr),
        ("runtime_per_photo.csv", timings), ("runtime_summary.csv", latency),
        ("paired.csv", paired), ("outcomes.csv", outcomes), ("disagreement_summary.csv", disagreements),
        ("calibration_metrics.csv", calibration), ("calibration_reliability.csv", reliability),
    ):
        if rows:
            write_csv(args.output / filename, rows)
    metadata.update(
        phase="holdout", photographs=len(scores), calibration_domain=len(held_out_predictions),
        manifest_sha256=manifest_hash, selection_sha256=selection_hash,
        source_sha256=source_hashes, policy=calibrated_policy_json(CALIBRATED_PPOCR_POLICY),
        git_revision=revision, repeats=args.repeats,
        bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
        timing="warmed CPU sessions; paired ROI wall time with alternating order; full auto and I/O excluded",
        promotion=promotion,
    )
    write_json(args.output / "run.json", metadata)
    print(json.dumps(dict(
        ocr=ocr[:3], paired=paired[:1], disagreements=disagreements, calibration=calibration, promotion=promotion,
    ), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "holdout"), required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-edge", type=int, default=800)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tesseract", type=Path)
    parser.add_argument("--tessdata", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "development":
        develop(args.output)
    else:
        if args.manifest is None or args.selection is None:
            parser.error("Holdout requires --manifest and the frozen development --selection")
        if args.repeats < 2 or args.repeats % 2:
            parser.error("Holdout repeats must be even and at least two")
        measure_holdout(args, parser)


if __name__ == "__main__":
    main()
