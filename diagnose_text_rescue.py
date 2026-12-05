"""Force-score both existing rescue views on the already evaluated triggered photos."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from algorithms import resolve_parameters
from algorithms.text_views import prepare_rescue_views
from benchmark_mill_ocr import digest, read_csv, write_csv
from benchmark_stroke_gate import samples
from benchmark_stroke_roi import enhance_run, score_reading
from prepare_extended_textocr import ROOT
from processing import protected_text_luma
from text_recognition import (
    MIN_RESCUE_CONFIDENCE, Reading, _agreement_key, _image_digest, recognize, resolve_engine, text_key,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--tesseract", type=Path)
    parser.add_argument("--tessdata", type=Path)
    args = parser.parse_args()
    experiment = args.experiment
    manifest = experiment / "holdout" / "manifest.csv"
    run = json.loads((experiment / "run.json").read_text(encoding="utf-8"))
    sources = run["source_sha256"]
    project = Path(__file__).resolve().parent
    if digest(manifest) != run["manifest_sha256"] or any(digest(project / f) != sha for f, sha in sources.items()):
        raise ValueError("Diagnostic requires the original frozen source code and photo manifest")
    engine = resolve_engine(args.tesseract, args.tessdata, "eng")
    if engine.tessdata is None or digest(engine.tessdata / "eng.traineddata") != run["model_sha256"]:
        raise ValueError("Diagnostic requires the same frozen OCR model")
    if digest(engine.executable) != run["tesseract_sha256"]:
        raise ValueError("Diagnostic requires the same OCR executable")
    triggered = {row["scene"] for row in read_csv(experiment / "runtime_per_photo.csv") if row["triggered"] == "1"}
    rows = []
    counted = defaultdict(int)
    names = ("rescue_gray", "rescue_binary")
    params = resolve_parameters("auto", run["auto_parameters"])
    for record, label, original, roi in samples(args.root, manifest, run["max_edge"], labels_path=None):
        if record["image_id"] not in triggered:
            continue
        image = enhance_run(original, params, Path(f"{record['image_id']}.jpg"))
        pictures = prepare_rescue_views(original[roi], image.output[roi], protected_text_luma(image, roi))
        readings = [Reading(name, *recognize(view, engine)) for name, view in zip(names, pictures)]
        distinct = _image_digest(pictures[0]) != _image_digest(pictures[1])
        agrees = bool(all(text_key(r.text) for r in readings)
                      and _agreement_key(readings[0].text) == _agreement_key(readings[1].text))
        confident = [bool(text_key(r.text)) and r.confidence >= MIN_RESCUE_CONFIDENCE for r in readings]
        both_confident = all(confident)
        joint = distinct and agrees and both_confident
        identity = dict(scene=record["image_id"], annotation_id=record["id"])
        for reading, qualifies in zip(readings, confident):
            row = score_reading(identity, reading.view, "posthoc_forced_candidate", label, reading)
            del row["ocr_ms"], row["total_ms"], row["needs_review"]
            rows.append(dict(**row, confidence=reading.confidence, qualifies=int(qualifies),
                             distinct_pair=int(distinct), agrees=int(agrees), both_confident=int(both_confident),
                             joint_eligible=int(joint)))
        counted["nonempty_agreement"] += agrees
        counted["distinct_pair"] += distinct
        counted["both_confident"] += both_confident
        counted["joint_eligible"] += joint
        if len(rows) % 32 == 0:
            print(f"Forced rescue diagnostics: {len(rows) // 2} photographs", flush=True)
    if not triggered or len(rows) != 2 * len(triggered):
        raise ValueError("Expected two forced OCR readings per triggered photograph")
    summary = []
    for name in names:
        selected = [row for row in rows if row["method"] == name]
        chars = sum(row["chars"] for row in selected)
        edits = sum(row["edits"] for row in selected)
        summary.append(dict(method=name, photographs=len(selected), chars=chars, edits=edits, cer=edits / chars,
                            exact=sum(row["exact"] for row in selected), empty=sum(row["empty"] for row in selected),
                            qualifies=sum(row["qualifies"] for row in selected), **counted))
    write_csv(experiment / "diagnostic_per_photo.csv", rows)
    write_csv(experiment / "diagnostic_summary.csv", summary)


if __name__ == "__main__":
    main()
