"""Freeze and evaluate a character-level PP-OCR replacement policy."""

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

from benchmark_mill_ocr import digest, read_csv, write_csv
from benchmark_ppocr_guard import (
    DEV_MANIFESTS as PREVIOUS_DEV_MANIFESTS,
    LEGACY_POLICY,
    PROJECT,
    SOURCES as PREVIOUS_SOURCES,
    decisions as base_decisions,
    reading_signature,
    reference_metrics,
    repository_revision,
    route_signature,
    setup,
    summarize,
)
from benchmark_ppocr_routing import edit_count, needs_fallback, verify_route
from benchmark_stroke_gate import samples
from benchmark_stroke_roi import enhance_run
from benchmark_text_rescue import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
from prepare_extended_textocr import ROOT
from text_recognition import (
    PPOCRCharacterGuard,
    PPOCRDisagreement,
    ppocr_character_evidence,
    read_ppocr_candidate,
    read_text_region,
    text_key,
)


DEV_MANIFESTS = {
    **PREVIOUS_DEV_MANIFESTS,
    "ppocr-guard": PROJECT / "results/ppocr-guard/holdout/manifest.csv",
}
DEV_PHOTOGRAPHS = 288
HOLDOUT_PHOTOGRAPHS = 96
GRID = {
    "min_character_confidence": (75, 85, 90, 94, 97, 99),
    "max_vote_margin": (0, 1, 2, 3, 4),
    "require_deletion_support": (False, True),
}
MAX_MEAN_LATENCY_INCREASE = 0.05
SOURCES = (
    "benchmark_ppocr_character.py", "prepare_ppocr_character_holdout.py",
    *PREVIOUS_SOURCES,
)


def artifacts_hash(paths):
    return {name: digest(path) for name, path in paths.items()}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def character_metrics(baseline, candidate):
    evidence = None
    if candidate is not None and text_key(baseline.selected.text):
        evidence = ppocr_character_evidence(baseline.selected, candidate, baseline.readings)
    if evidence is None:
        return dict.fromkeys(("disagreement_kind", "tesseract_votes", "candidate_votes", "disagreement_confidence"), "")
    return dict(
        disagreement_kind=evidence.kind,
        tesseract_votes=evidence.tesseract_votes,
        candidate_votes=evidence.candidate_votes,
        disagreement_confidence=evidence.character_confidence if evidence.character_confidence is not None else "",
    )


def observe_development(root, max_edge, params, engine, recognizer):
    """Run the original OCR and at most one supplemental inference per ROI."""
    rows = []
    for cohort, manifest in DEV_MANIFESTS.items():
        for index, (record, label, original, roi) in enumerate(samples(root, manifest, max_edge, labels_path=None), 1):
            run = enhance_run(original, params, Path(record["image_id"] + ".jpg"))
            baseline = read_text_region(run.original[roi], run.output[roi], engine)
            candidate = None
            if needs_fallback(baseline.selected):
                candidate = read_ppocr_candidate(run.original[roi], recognizer, "raw", with_characters=True)
            rows.append(dict(
                cohort=cohort, scene=record["image_id"], annotation_id=record["id"],
                **reference_metrics(baseline.selected, candidate, text_key(label)),
                **character_metrics(baseline, candidate),
            ))
            if index % 8 == 0:
                print(f"Character evidence development {cohort}: {index} photographs", flush=True)
    return rows


def proposed_policies():
    yield "legacy", LEGACY_POLICY
    for score, margin, deletion in product(*GRID.values()):
        guard = PPOCRCharacterGuard(score, margin, deletion)
        yield "character", replace(LEGACY_POLICY, character_guard=guard)


def decisions(row, policy):
    called, accepted = base_decisions(row, policy)
    guard = policy.character_guard
    kind = row["disagreement_kind"]
    if accepted and guard is not None and kind:
        score = row["disagreement_confidence"]
        evidence = PPOCRDisagreement(
            kind, row["tesseract_votes"], row["candidate_votes"], None if score == "" else score,
        )
        accepted = guard.accepts(evidence)
    return called, accepted


def development_summary(rows, policy):
    """Reuse one set of engine readings for each threshold combination."""
    calls = 0
    accepted = []
    for row in rows:
        called, adopted = decisions(row, policy)
        calls += called
        if adopted:
            accepted.append(row)
    chars = sum(row["chars"] for row in rows)
    baseline_edits = sum(row["baseline_edits"] for row in rows)
    baseline_exact = sum(row["baseline_exact"] for row in rows)
    deltas = [row["candidate_reference_edits"] - row["baseline_edits"] for row in accepted]
    edits = baseline_edits + sum(deltas)
    return dict(
        photographs=len(rows), chars=chars, baseline_edits=baseline_edits, edits=edits, cer=edits / chars,
        baseline_exact=baseline_exact,
        exact=baseline_exact + sum(row["candidate_exact"] - row["baseline_exact"] for row in accepted),
        ppocr_calls=calls, accepted=len(accepted),
        blank_filled=sum(row["baseline_empty"] for row in accepted),
        improved=sum(delta < 0 for delta in deltas),
        false_replacements=sum(delta > 0 for delta in deltas),
        exact_became_wrong=sum(row["baseline_exact"] and not row["candidate_exact"] for row in accepted),
        one_edit_eligible=sum(
            bool(row["disagreement_kind"]) and decisions(row, LEGACY_POLICY)[1] for row in rows
        ),
        one_edit_accepted=sum(bool(row["disagreement_kind"]) for row in accepted),
    )


def rank_key(summary):
    """Prefer fewer newly wrong exact reads before CER, with a fixed tie break."""
    return (
        summary["exact_became_wrong"], summary["edits"], summary["false_replacements"],
        summary["kind"] == "legacy",
        -float(summary["min_character_confidence"] or 0),
        int(summary["max_vote_margin"] or 0),
        not summary["require_deletion_support"],
    )


def evidence_groups(rows, *, include_cohorts=False):
    yield "all", rows
    for name, condition in (
        ("blank", lambda row: row["baseline_empty"]),
        ("eligible_one_edit", lambda row: row["disagreement_kind"] and decisions(row, LEGACY_POLICY)[1]),
        ("substitution", lambda row: row["disagreement_kind"] == "substitution" and decisions(row, LEGACY_POLICY)[1]),
        ("insertion", lambda row: row["disagreement_kind"] == "insertion" and decisions(row, LEGACY_POLICY)[1]),
        ("deletion", lambda row: row["disagreement_kind"] == "deletion" and decisions(row, LEGACY_POLICY)[1]),
    ):
        subset = [row for row in rows if condition(row)]
        if subset:
            yield name, subset
    if include_cohorts:
        for cohort in DEV_MANIFESTS:
            yield cohort, [row for row in rows if row["cohort"] == cohort]


def rank_development(rows, output):
    ranked = []
    for kind, policy in proposed_policies():
        guard = policy.character_guard
        configuration = asdict(guard) if guard else dict.fromkeys(GRID, "")
        ranked.append((dict(kind=kind, **configuration, **development_summary(rows, policy)), policy))
    ranked.sort(key=lambda item: rank_key(item[0]))
    numbered = [(dict(rank=rank, **summary), policy) for rank, (summary, policy) in enumerate(ranked, 1)]
    combined = [
        (summary, policy) for summary, policy in numbered
        if policy.character_guard is not None and policy.character_guard.max_vote_margin < 4
    ]
    best, selected = combined[0]
    anchor = next(summary for summary, policy in numbered if policy == LEGACY_POLICY)
    ablation = next(summary for summary, policy in numbered
                    if policy.character_guard is not None
                    and policy.character_guard.max_vote_margin == 4
                    and not policy.character_guard.require_deletion_support)
    repairs = retained_prior_repairs(rows, selected)
    grid = output / "policy_grid.csv"
    write_csv(grid, [summary for summary, _ in numbered])
    write_csv(output / "development_summary.csv", [
        dict(group=group, method=method, **development_summary(subset, policy))
        for group, subset in evidence_groups(rows, include_cohorts=True)
        for method, policy in (("legacy", LEGACY_POLICY), ("character", selected))
    ])
    selection = dict(
        policy=asdict(selected), grid=GRID, grid_size=len(numbered), selected=best, legacy=anchor,
        character_only_ablation=ablation, previously_blocked_repairs=repairs,
        combined_selection="best ranked active character floor and max_vote_margin < 4",
        objective=[
            "minimum exact-to-wrong changes", "minimum character edits", "minimum false replacements",
            "guarded rule on tie", "higher character floor", "lower vote margin", "deletion consensus on tie",
        ],
        promotion_gate=dict(
            accuracy="CER or false replacements strictly better; CER, false replacements and exact-to-wrong all non-inferior",
            blank_rescue="same outputs on each baseline-empty ROI",
            max_mean_roi_latency_increase=MAX_MEAN_LATENCY_INCREASE,
        ),
        development_per_photo_sha256=digest(output / "development_per_photo.csv"),
        policy_grid_sha256=digest(grid),
    )
    write_json(output / "selection.json", selection)
    print(json.dumps(dict(selected=best, legacy=anchor, previously_blocked_repairs=repairs), indent=2), flush=True)


def retained_prior_repairs(rows, policy):
    """Count recoveries on the previous PP-OCR guard cohort, now development."""
    source = PROJECT / "results/ppocr-guard/ocr_per_photo.csv"
    previous = {row["scene"]: row for row in read_csv(source)}
    blocked, restored = 0, 0
    for row in rows:
        if row["cohort"] != "ppocr-guard":
            continue
        old = previous[row["scene"]]
        if row["annotation_id"] != old["annotation_id"] or row["baseline_edits"] != int(old["baseline_edits"]):
            raise ValueError(f"Prior cohort baseline changed for {row['scene']}")
        if int(old["guarded_edits"]) <= int(old["legacy_edits"]):
            continue
        if not decisions(row, LEGACY_POLICY)[1] or row["candidate_reference_edits"] != int(old["legacy_edits"]):
            raise ValueError(f"Prior cohort legacy PP-OCR changed for {row['scene']}")
        blocked += 1
        restored += decisions(row, policy)[1]
    return dict(blocked=blocked, restored=restored, prior_evidence_sha256=digest(source))


def load_development(output):
    integer_fields = (
        "chars", "baseline_chars", "baseline_empty", "baseline_edits", "baseline_exact", "triggered",
        "candidate_eligible", "candidate_chars", "candidate_reference_edits", "candidate_exact",
        "candidate_edits_from_baseline", "candidate_single_substitution", "tesseract_votes", "candidate_votes",
    )
    real_fields = ("baseline_confidence", "candidate_confidence", "candidate_edit_fraction", "disagreement_confidence")
    rows = read_csv(output / "development_per_photo.csv")
    for row in rows:
        for fields, convert in ((integer_fields, int), (real_fields, float)):
            for field in fields:
                if row[field] != "":
                    row[field] = convert(row[field])
    validate_dev_rows(rows)
    metadata = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if metadata["manifests_sha256"] != artifacts_hash(DEV_MANIFESTS):
        raise ValueError("Development benchmark evidence does not match the frozen manifests")
    return rows


def validate_dev_rows(rows):
    if (len(rows) != DEV_PHOTOGRAPHS or len({row["scene"] for row in rows}) != DEV_PHOTOGRAPHS
            or Counter(row["cohort"] for row in rows) != dict.fromkeys(DEV_MANIFESTS, 96)):
        raise ValueError("Development must include three disjoint 96-photograph cohorts")


def compare_roi(run, roi, engine, recognizer, policy, index, repeats):
    from processing import read_run_text_region

    routes = (("legacy", LEGACY_POLICY), ("guarded", policy))
    times = {name: [] for name, _ in routes}
    candidates = {name: [] for name, _ in routes}
    previous = None
    for repeat in range(repeats):
        reports = {}
        order = routes if (index + repeat) % 2 == 0 else routes[::-1]
        for name, method in order:
            start = perf_counter()
            route = read_run_text_region(run, roi, engine, ppocr=recognizer, policy=method)
            times[name].append((perf_counter() - start) * 1000)
            candidates[name].append(1000 * route.candidate_seconds)
            reports[name] = route
        signatures = {
            name: (route_signature(route), tuple(reader.character_confidences for reader in route.candidates))
            for name, route in reports.items()
        }
        if previous is not None and signatures != previous:
            raise ValueError(f"Repeated OCR results changed for {run.source.name}")
        previous = signatures
    return reports, dict(
        full_auto_ms=run.seconds * 1000,
        **{f"{name}_roi_ms": median(values) for name, values in times.items()},
        **{f"{name}_candidate_ms": median(values) for name, values in candidates.items()},
    )


def verify_pair(run, legacy, guarded, row, policy):
    old_views = tuple(reading_signature(view) for view in legacy.baseline.readings)
    new_views = tuple(reading_signature(view) for view in guarded.baseline.readings)
    if old_views != new_views:
        raise ValueError(f"Tesseract view evidence changed on {run.source.name}")
    if len(legacy.candidates) != len(guarded.candidates):
        raise ValueError(f"The single-edit guard changed OCR calls on {run.source.name}")
    if legacy.candidates and reading_signature(legacy.candidates[0]) != reading_signature(guarded.candidates[0]):
        raise ValueError(f"Character evidence changed the PP-OCR line read on {run.source.name}")
    if row["baseline_empty"] or not row["disagreement_kind"]:
        if route_signature(legacy) != route_signature(guarded):
            raise ValueError(f"Non-disputed read changed on {run.source.name}")
    for route, method in ((legacy, LEGACY_POLICY), (guarded, policy)):
        _, accepted = verify_route(run, legacy.baseline, route)
        called, expected = decisions(row, method)
        if route.ocr_calls != int(called) or accepted != expected:
            raise ValueError(f"Measured route diverged from the frozen policy on {run.source.name}")


def observe_holdout(data, params, engine, recognizer, policy, repeats):
    scores, timings = [], []
    for index, (record, label, original, roi) in enumerate(data):
        run = enhance_run(original, params, Path(record["image_id"] + ".jpg"))
        routes, timing = compare_roi(run, roi, engine, recognizer, policy, index, repeats)
        legacy, guarded = routes["legacy"], routes["guarded"]
        reference = text_key(label)
        candidate = guarded.candidates[0] if guarded.candidates else None
        score = dict(
            scene=record["image_id"], annotation_id=record["id"],
            **reference_metrics(legacy.baseline.selected, candidate, reference),
            **character_metrics(legacy.baseline, candidate),
        )
        verify_pair(run, legacy, guarded, score, policy)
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
            scene=score["scene"], annotation_id=score["annotation_id"], **timing,
            roi_delta_ms=timing["guarded_roi_ms"] - timing["legacy_roi_ms"],
        ))
        if (index + 1) % 8 == 0:
            print(f"Character-evidence holdout: {index + 1} photographs", flush=True)
    return scores, timings


def promotion_result(ocr, paired):
    legacy, guarded = ocr[1:3]
    if (legacy["group"], legacy["method"], guarded["group"], guarded["method"]) != ("all", "legacy", "all", "guarded"):
        raise ValueError("Unexpected benchmark summary order")
    improved = guarded["edits"] < legacy["edits"] or guarded["false_replacements"] < legacy["false_replacements"]
    no_degradation = all(guarded[key] <= legacy[key] for key in ("edits", "false_replacements", "exact_became_wrong"))
    blank_counts_unchanged = all(guarded[key] == legacy[key] for key in ("blank_filled", "blank_became_exact"))
    latency_passed = paired[0]["mean_roi_delta_percent"] <= 100 * MAX_MEAN_LATENCY_INCREASE
    return dict(
        promote=improved and no_degradation and blank_counts_unchanged and latency_passed,
        accuracy_improved=improved, no_accuracy_degradation=no_degradation,
        blank_rescue_unchanged=blank_counts_unchanged, mean_latency_within_gate=latency_passed,
        max_mean_roi_latency_increase=MAX_MEAN_LATENCY_INCREASE,
    )


def verify_holdout_manifest(manifest):
    manifest_hash = digest(manifest)
    selection = json.loads(manifest.with_name("selection.json").read_text(encoding="utf-8"))
    if selection["manifest_sha256"] != manifest_hash:
        raise ValueError("Holdout manifest does not match the frozen photo selection")
    dev_ids = {row["image_id"] for path in DEV_MANIFESTS.values() for row in read_csv(path)}
    ids = [row["image_id"] for row in read_csv(manifest)]
    if len(ids) != HOLDOUT_PHOTOGRAPHS or len(set(ids)) != HOLDOUT_PHOTOGRAPHS or dev_ids.intersection(ids):
        raise ValueError("Use 96 different holdout photographs outside all development cohorts")
    return manifest_hash


def save_holdout(args, parser, params, engine, recognizer, warm, roi, metadata):
    from text_recognition import CHARACTER_PPOCR_POLICY

    if args.manifest is None or args.selection is None:
        parser.error("Holdout requires --manifest and frozen development --selection")
    if args.repeats < 2 or args.repeats % 2:
        parser.error("Holdout repeats must be even and at least two")
    selection_hash = digest(args.selection)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if {"calibrated_guard": None, **selection["policy"]} != asdict(CHARACTER_PPOCR_POLICY):
        parser.error("The character policy must match the frozen development selection")
    if selection["promotion_gate"]["max_mean_roi_latency_increase"] != MAX_MEAN_LATENCY_INCREASE:
        parser.error("The benchmark latency gate must match the frozen promotion gate")
    for name in ("development_per_photo", "policy_grid"):
        if selection[name + "_sha256"] != digest(args.selection.with_name(name + ".csv")):
            parser.error(f"Frozen development evidence changed: {name}.csv")
    manifest_hash = verify_holdout_manifest(args.manifest)
    source_paths = {name: PROJECT / name for name in SOURCES}
    source_hashes = artifacts_hash(source_paths)
    revision = repository_revision()
    compare_roi(warm, roi, engine, recognizer, CHARACTER_PPOCR_POLICY, 0, args.repeats)
    scores, timings = observe_holdout(
        samples(args.root, args.manifest, args.max_edge, labels_path=None),
        params, engine, recognizer, CHARACTER_PPOCR_POLICY, args.repeats,
    )
    if (manifest_hash != digest(args.manifest) or selection_hash != digest(args.selection)
            or source_hashes != artifacts_hash(source_paths)):
        raise ValueError("The frozen benchmark code or inputs changed during measurement")

    ocr, latency, paired, outcomes = summarize(scores, timings)
    promotion = promotion_result(ocr, paired)
    character_summary = [
        dict(group=group, method=method, **development_summary(subset, policy))
        for group, subset in evidence_groups(scores)
        for method, policy in (("legacy", LEGACY_POLICY), ("character", CHARACTER_PPOCR_POLICY))
    ]
    for filename, rows in (
        ("ocr_per_photo.csv", scores), ("ocr_summary.csv", ocr), ("runtime_per_photo.csv", timings),
        ("runtime_summary.csv", latency), ("paired.csv", paired), ("outcomes.csv", outcomes),
        ("character_summary.csv", character_summary),
    ):
        write_csv(args.output / filename, rows)
    metadata.update(
        phase="holdout", photographs=len(scores), manifest_sha256=manifest_hash,
        policy_selection_sha256=selection_hash, source_sha256=source_hashes, policy=asdict(CHARACTER_PPOCR_POLICY),
        git_revision=revision,
        repeats=args.repeats, bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
        timing="warmed CPU sessions; paired ROI wall time with alternating order; full auto and I/O excluded",
        promotion=promotion,
    )
    print(json.dumps(dict(ocr=ocr[:3], paired=paired[:1], promotion=promotion), indent=2), flush=True)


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
        manifests = artifacts_hash(DEV_MANIFESTS)
        rows = observe_development(args.root, args.max_edge, params, engine, recognizer)
        validate_dev_rows(rows)
        if manifests != artifacts_hash(DEV_MANIFESTS):
            raise ValueError("Development manifests changed during OCR")
        write_csv(args.output / "development_per_photo.csv", rows)
        character_sources = {name: PROJECT / name for name in ("text_recognition.py", "ppocr_recognition.py")}
        metadata.update(
            phase="development", photographs=len(rows), manifests_sha256=manifests,
            feature_source_sha256=artifacts_hash(character_sources),
        )
        rank_development(rows, args.output)
    else:
        save_holdout(args, parser, params, engine, recognizer, warm, roi, metadata)
    write_json(args.output / "run.json", metadata)


if __name__ == "__main__":
    main()
