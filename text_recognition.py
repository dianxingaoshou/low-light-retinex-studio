"""Offline OCR of a selected line, with agreement across local image views."""

import csv
import hashlib
import io
import math
import os
import shutil
import subprocess
import unicodedata
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from operator import itemgetter
from pathlib import Path
from tempfile import gettempdir
from time import perf_counter
from typing import Literal

import numpy as np
from PIL import Image

from algorithms.color import rgb_to_gray, to_uint8
from algorithms.text_views import prepare_protected_text_view, prepare_rescue_views, prepare_text_views


MIN_OCR_CONFIDENCE = 70
MIN_RESCUE_CONFIDENCE = 80


@dataclass(frozen=True)
class Engine:
    executable: Path
    tessdata: Path | None = None
    language: str = "eng"

    def command(self) -> list[str]:
        options = ["--tessdata-dir", str(self.tessdata)] if self.tessdata is not None else []
        return [str(self.executable), "stdin", "stdout", *options, "-l", self.language, "--oem", "1",
                "--psm", "7", "-c", "tessedit_create_tsv=1"]


@dataclass(frozen=True)
class Reading:
    view: str
    text: str
    confidence: float
    seconds: float
    distinct: bool = True
    character_confidences: tuple[float, ...] = ()


@dataclass(frozen=True)
class TextResult:
    selected: Reading
    confidence_only: Reading
    readings: tuple[Reading, ...]
    agreement: int
    needs_review: bool
    evidence: Image.Image
    seconds: float


@dataclass(frozen=True)
class TextRoute:
    baseline: TextResult
    result: TextResult
    protected: Reading | None
    reason: str
    candidate_seconds: float
    seconds: float


@dataclass(frozen=True)
class RescueRoute:
    baseline: TextResult
    result: TextResult
    candidates: tuple[Reading, ...]
    reason: str
    ocr_calls: int
    candidate_seconds: float
    seconds: float


@dataclass(frozen=True)
class PPOCRReplacementGuard:
    """Additional requirements for replacing a nonempty first read."""

    tesseract_max: float
    single_edit_tesseract_max: float
    max_edit_fraction: float

    def allows_tesseract_score(self, score: float) -> bool:
        return math.isfinite(score) and 0 <= score <= self.tesseract_max


@dataclass(frozen=True)
class PPOCRDisagreement:
    kind: Literal["substitution", "insertion", "deletion"]
    tesseract_votes: int
    candidate_votes: int
    character_confidence: float | None


@dataclass(frozen=True)
class PPOCRCharacterGuard:
    """Requirements for accepting a PP-OCR reading one edit from Tesseract."""

    min_character_confidence: float
    max_vote_margin: int
    require_deletion_support: bool

    def accepts(self, evidence: PPOCRDisagreement) -> bool:
        confidence = evidence.character_confidence
        return (
            confidence is not None
            and self.min_character_confidence <= confidence <= 100
            and evidence.tesseract_votes > 0
            and evidence.tesseract_votes - evidence.candidate_votes <= self.max_vote_margin
            and (evidence.kind != "deletion" or not self.require_deletion_support or evidence.candidate_votes > 0)
        )


def calibrated_exact_probability(score: float, knots: tuple[tuple[float, float], ...]) -> float | None:
    """Interpolate the learned exact-read rate for a valid raw confidence."""
    if not knots or not 0 <= score <= 100:
        return None
    upper = bisect_right(knots, score, key=itemgetter(0))
    if upper == 0:
        return knots[0][1]
    if upper == len(knots):
        return knots[-1][1]
    low_score, low_probability = knots[upper - 1]
    high_score, high_probability = knots[upper]
    weight = (score - low_score) / (high_score - low_score)
    return low_probability + weight * (high_probability - low_probability)


@dataclass(frozen=True)
class PPOCRCalibratedRule:
    min_ppocr_probability: float
    min_probability_gap: float
    max_edit_fraction: float = 1.0
    min_character_confidence: float | None = None
    max_vote_margin: int | None = None

    def accepts(
        self, tesseract_probability: float, ppocr_probability: float, edit_fraction: float,
        evidence: PPOCRDisagreement | None = None,
    ) -> bool:
        if not (
            ppocr_probability >= self.min_ppocr_probability
            and ppocr_probability - tesseract_probability >= self.min_probability_gap
            and edit_fraction <= self.max_edit_fraction
        ):
            return False
        if self.min_character_confidence is not None and (
            evidence is None or evidence.character_confidence is None
            or not self.min_character_confidence <= evidence.character_confidence <= 100
        ):
            return False
        if self.max_vote_margin is not None and (
            evidence is None or evidence.tesseract_votes < 1
            or evidence.tesseract_votes - evidence.candidate_votes > self.max_vote_margin
        ):
            return False
        return True


@dataclass(frozen=True)
class PPOCRCalibratedGuard:
    tesseract_knots: tuple[tuple[float, float], ...]
    ppocr_knots: tuple[tuple[float, float], ...]
    single: PPOCRCalibratedRule
    multiple: PPOCRCalibratedRule
    min_ppocr_score: float = 0.0

    def accepts(
        self, tesseract_score: float, ppocr_score: float, edits: int, edit_fraction: float,
        evidence: PPOCRDisagreement | None = None,
    ) -> bool:
        if ppocr_score < self.min_ppocr_score:
            return False
        tesseract_probability = calibrated_exact_probability(tesseract_score, self.tesseract_knots)
        ppocr_probability = calibrated_exact_probability(ppocr_score, self.ppocr_knots)
        if tesseract_probability is None or ppocr_probability is None:
            return False
        rule = self.single if edits == 1 else self.multiple
        return rule.accepts(tesseract_probability, ppocr_probability, edit_fraction, evidence)


@dataclass(frozen=True)
class PPOCRPolicy:
    input_mode: Literal["raw", "enhanced", "agree"]
    blank_confidence: float
    replacement_confidence: float
    replacement_guard: PPOCRReplacementGuard | None = None
    character_guard: PPOCRCharacterGuard | None = None
    calibrated_guard: PPOCRCalibratedGuard | None = None


DEFAULT_PPOCR_POLICY = PPOCRPolicy("raw", 60, 60)
# Frozen for the paired evaluation in results/ppocr-guard/dev/selection.json.
GUARDED_PPOCR_POLICY = PPOCRPolicy(
    "raw", 60, 60,
    PPOCRReplacementGuard(tesseract_max=60, single_edit_tesseract_max=-1, max_edit_fraction=1),
)
# Frozen for results/ppocr-character based on the development photographs.
CHARACTER_PPOCR_POLICY = PPOCRPolicy(
    "raw", 60, 60,
    character_guard=PPOCRCharacterGuard(
        min_character_confidence=99, max_vote_margin=3, require_deletion_support=False,
    ),
)
# Frozen for results/ppocr-calibrated. The calibration curves use four development cohorts.
CALIBRATED_PPOCR_POLICY = PPOCRPolicy(
    "raw", 60, 60,
    calibrated_guard=PPOCRCalibratedGuard(
        tesseract_knots=(
            (5.072700571428571, 0.003898635477582846),
            (20.437257873214286, 0.003898635477582846),
            (32.01596134821428, 0.013157894736842105),
            (42.27173408316327, 0.013157894736842105),
            (49.49384085714286, 0.013157894736842105),
            (60.91577765293328, 0.030820293978188716),
        ),
        ppocr_knots=(
            (52.744868346623015, 0.14603638726445745),
            (76.80637577601841, 0.2293697205977908),
            (86.35305159432548, 0.5627030539311241),
            (91.90139961242676, 0.6460363872644574),
            (97.51254681178501, 0.7293697205977908),
            (99.68138727648505, 0.8718191876086613),
        ),
        single=PPOCRCalibratedRule(min_ppocr_probability=0.20, min_probability_gap=0.10),
        multiple=PPOCRCalibratedRule(min_ppocr_probability=0.10, min_probability_gap=0.10),
        min_ppocr_score=21.278345108032227,
    ),
)


def resolve_engine(executable=None, tessdata=None, language=None) -> Engine:
    provided = executable or os.environ.get("RETINEX_TESSERACT")
    model = tessdata or os.environ.get("RETINEX_TESSDATA")
    language = language or os.environ.get("RETINEX_OCR_LANGUAGE", "eng")
    # The course project already has a pinned local OCR environment for its
    # previous MILL experiments. A regular Tesseract installation also works.
    cached = Path(gettempdir()) / "retinex-mill-ocr"
    bundled = cached / "tesseract" / "tesseract.exe"
    if provided:
        binary = Path(provided)
    elif bundled.is_file():
        binary = bundled
        fixed = cached / "tessdata-fast-fixed"
        if model is None and all((fixed / (name + ".traineddata")).is_file() for name in language.split("+")):
            model = fixed
    else:
        installed = shutil.which("tesseract")
        binary = Path(installed) if installed else Path(os.environ.get("ProgramFiles", "C:/Program Files")) / (
            "Tesseract-OCR/tesseract.exe"
        )
    if not binary.is_file():
        raise ValueError("文字识读需要本机 Tesseract。安装后可在 PATH 中提供 tesseract，或设置 RETINEX_TESSERACT。")
    model_dir = Path(model) if model is not None else None
    if model_dir is not None and not model_dir.is_dir():
        raise ValueError(f"OCR 模型目录不存在 {model_dir}")
    return Engine(binary, model_dir, language)


def text_key(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def ppocr_replacement_difference(first: str, second: str) -> tuple[int, float]:
    """Return the unit-cost edit count and its fraction of the longer read."""
    first, second = text_key(first), text_key(second)
    previous = list(range(len(second) + 1))
    for index, char in enumerate(first, 1):
        current = [index]
        for column, other in enumerate(second, 1):
            current.append(min(current[-1] + 1, previous[column] + 1, previous[column - 1] + (char != other)))
        previous = current
    edits = previous[-1]
    length = max(len(first), len(second))
    return edits, edits / length if length else 0.0


def ppocr_character_evidence(
    baseline: Reading, candidate: Reading, views: tuple[Reading, ...],
) -> PPOCRDisagreement | None:
    """Collect Tesseract votes and PP-OCR scores for a single normalized edit."""
    first, second = text_key(baseline.text), text_key(candidate.text)
    if len(first) == len(second):
        kind = "substitution"
        positions = [index for index, (left, right) in enumerate(zip(first, second)) if left != right]
        if len(positions) != 1:
            return None
    elif abs(len(first) - len(second)) == 1:
        kind = "insertion" if len(first) < len(second) else "deletion"
        shorter, longer = (first, second) if kind == "insertion" else (second, first)
        positions = [index for index in range(len(longer)) if longer[:index] + longer[index + 1:] == shorter]
        if not positions:
            return None
        if kind == "deletion":
            # An omitted symbol has no PP-OCR score. Use the neighboring emitted symbols.
            positions = sorted({anchor for index in positions for anchor in (index - 1, index)
                                if 0 <= anchor < len(second)})
    else:
        return None

    votes = Counter(text_key(view.text) for view in views if view.distinct)
    score = None
    if positions and len(candidate.text) == len(candidate.character_confidences):
        pieces = [text_key(char) for char in candidate.text]
        if "".join(pieces) == second:
            scores = [value for piece, value in zip(pieces, candidate.character_confidences) for _ in piece]
            disputed = [scores[index] for index in positions]
            if all(math.isfinite(value) and 0 <= value <= 100 for value in disputed):
                score = min(disputed)
    return PPOCRDisagreement(kind, votes[first] if first else 0, votes[second] if second else 0, score)


def _agreement_key(text: str) -> str:
    # Punctuation and case can carry information in equipment codes.
    return " ".join(unicodedata.normalize("NFKC", text).split())


def parse_tsv(output: str) -> tuple[str, float]:
    rows = csv.DictReader(io.StringIO(output), delimiter="\t", quoting=csv.QUOTE_NONE)
    if not {"level", "text", "conf"}.issubset(rows.fieldnames or ()):
        raise ValueError("Tesseract 未返回可读取的逐词结果。")
    words = [(row["text"].strip(), float(row["conf"])) for row in rows
             if row["level"] == "5" and row["text"] and text_key(row["text"])]
    weights = [len(text_key(word)) for word, _ in words]
    confidence = sum(weight * score for weight, (_, score) in zip(weights, words)) / sum(weights) if weights else 0.0
    return " ".join(word for word, _ in words), confidence


def recognize(image: Image.Image, engine: Engine) -> tuple[str, float, float]:
    payload = io.BytesIO()
    image.save(payload, format="PNG", dpi=(300, 300))
    start = perf_counter()
    try:
        result = subprocess.run(engine.command(), input=payload.getvalue(), capture_output=True, timeout=15,
                                env={**os.environ, "OMP_THREAD_LIMIT": "1"},
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as error:
        raise ValueError("文字识读超时，请缩小到一行文字后重试。") from error
    if result.returncode:
        message = result.stderr.decode("utf-8", "replace").strip()
        raise ValueError(message or "Tesseract 无法识读此选区。")
    text, confidence = parse_tsv(result.stdout.decode("utf-8", "replace"))
    return text, confidence, perf_counter() - start


def choose_reading(readings: tuple[Reading, ...]) -> tuple[Reading, Reading, int, bool]:
    candidates = [r for r in readings if r.distinct and text_key(r.text)]
    if not candidates:
        return readings[0], readings[0], 0, True
    counts = Counter(_agreement_key(r.text) for r in candidates)
    confidence_only = max(candidates, key=lambda r: r.confidence)

    def score(reading):
        return reading.confidence + 12 * min(2, counts[_agreement_key(reading.text)] - 1)

    top = max(candidates, key=score)
    word = _agreement_key(top.text)
    opposition = max((score(r) for r in candidates if _agreement_key(r.text) != word), default=0)
    votes = counts[word]
    review = votes < 2 or top.confidence < MIN_OCR_CONFIDENCE or score(top) - opposition < 10
    return top, confidence_only, votes, review


def _image_digest(image):
    return image.size, image.mode, hashlib.sha256(image.tobytes()).digest()


def _read_view(name, image, engine, observations, digest=None):
    digest = _image_digest(image) if digest is None else digest
    distinct = digest not in observations
    if distinct:
        observations[digest] = recognize(image, engine)
    return Reading(name, *observations[digest], distinct)


def _read_text_region(original, enhanced, engine, observations):
    start = perf_counter()
    images = prepare_text_views(original, enhanced)
    readings = tuple(_read_view(name, image, engine, observations) for name, image in images.items())
    top, strongest, votes, review = choose_reading(readings)
    return TextResult(top, strongest, readings, votes, review, images[top.view], perf_counter() - start)


def read_text_region(original, enhanced, engine: Engine | None = None) -> TextResult:
    return _read_text_region(original, enhanced, engine or resolve_engine(), {})


def read_text_with_protection(
    original: np.ndarray, enhanced: np.ndarray,
    protection: Callable[[], np.ndarray | None] | None,
    engine: Engine | None = None,
) -> TextRoute:
    """Offer a protected evidence view only when it confirms the original reading."""
    start = perf_counter()
    engine = engine or resolve_engine()
    observations = {}
    baseline = _read_text_region(original, enhanced, engine, observations)
    enhanced_reading = next(reading for reading in baseline.readings if reading.view == "enhanced")
    selected_key = _agreement_key(baseline.selected.text)
    if protection is None:
        return TextRoute(baseline, baseline, None, "unavailable", 0, perf_counter() - start)
    if (baseline.needs_review or enhanced_reading.confidence < MIN_OCR_CONFIDENCE
            or _agreement_key(enhanced_reading.text) != selected_key):
        return TextRoute(baseline, baseline, None, "baseline_review", 0, perf_counter() - start)

    candidate_start = perf_counter()

    def finish(reason, protected=None, result=baseline):
        now = perf_counter()
        return TextRoute(baseline, result, protected, reason, now - candidate_start, now - start)

    luma = protection()
    if luma is None:
        return finish("unchanged")
    image = prepare_protected_text_view(luma)
    try:
        protected = _read_view("protected", image, engine, observations)
    except (ValueError, OSError):
        return finish("candidate_error")
    if not protected.distinct:
        return finish("unchanged", protected)
    if protected.confidence < MIN_OCR_CONFIDENCE or not text_key(protected.text):
        return finish("low_confidence", protected)
    if _agreement_key(protected.text) != selected_key:
        return finish("disagreement", protected)
    if protected.confidence < max(enhanced_reading.confidence, baseline.selected.confidence):
        return finish("lower_confidence", protected)
    result = replace(baseline, selected=replace(protected, text=baseline.selected.text),
                     readings=(*baseline.readings, protected), evidence=image)
    return finish("accepted", protected, result)


def read_text_with_rescue(
    original: np.ndarray, enhanced: np.ndarray,
    protection: Callable[[], np.ndarray | None] | None,
    engine: Engine | None = None,
) -> RescueRoute:
    """Retry weak OCR only when two distinct preprocessing views agree."""
    start = perf_counter()
    engine = engine or resolve_engine()
    observations = {}
    baseline = _read_text_region(original, enhanced, engine, observations)
    if protection is None:
        return RescueRoute(baseline, baseline, (), "unavailable", 0, 0, perf_counter() - start)
    if text_key(baseline.selected.text) and baseline.selected.confidence >= MIN_OCR_CONFIDENCE:
        return RescueRoute(baseline, baseline, (), "baseline_confident", 0, 0, perf_counter() - start)

    candidate_start = perf_counter()
    candidates = []
    calls = 0

    def finish(reason, result=baseline):
        now = perf_counter()
        return RescueRoute(baseline, result, tuple(candidates), reason, calls, now - candidate_start, now - start)

    try:
        gray, binary = prepare_rescue_views(original, enhanced, protection())
    except (ValueError, OSError):
        return finish("candidate_error")
    digests = _image_digest(gray), _image_digest(binary)
    if digests[0] == digests[1]:
        return finish("identical_views")

    for name, image, digest in zip(("rescue_gray", "rescue_binary"), (gray, binary), digests):
        calls += int(digest not in observations)
        try:
            reading = _read_view(name, image, engine, observations, digest)
        except (ValueError, OSError):
            return finish("candidate_error")
        candidates.append(reading)
        if not text_key(reading.text) or not reading.confidence >= MIN_RESCUE_CONFIDENCE:
            return finish("low_confidence")

    if _agreement_key(candidates[0].text) != _agreement_key(candidates[1].text):
        return finish("disagreement")
    selected = max(candidates, key=lambda reading: reading.confidence)
    evidence = gray if selected.view == "rescue_gray" else binary
    readings = (*baseline.readings, *candidates)
    result = TextResult(selected, max((r for r in readings if text_key(r.text)), key=lambda r: r.confidence),
                        readings, len(candidates), False, evidence, perf_counter() - start)
    return finish("rescued", result)


def read_ppocr_candidate(image: np.ndarray, ppocr, source: str, *, with_characters: bool = False) -> Reading:
    start = perf_counter()
    pixels = Image.fromarray(to_uint8(image))
    detailed = getattr(ppocr, "with_characters", None) if with_characters else None
    if detailed is not None:
        text, confidence, scores = detailed(pixels)
    else:
        text, confidence = ppocr(pixels)
        scores = ()
    return Reading(f"ppocr_{source}", text, float(confidence), perf_counter() - start, character_confidences=scores)


def choose_ppocr_candidate(
    baseline: Reading, candidates: tuple[Reading, ...], policy: PPOCRPolicy,
    *, tesseract_views: tuple[Reading, ...] = (),
) -> tuple[Reading | None, str]:
    """Decide whether a second recognizer has enough evidence to replace a weak read."""
    has_baseline = bool(text_key(baseline.text))
    threshold = policy.replacement_confidence if has_baseline else policy.blank_confidence
    guard = policy.replacement_guard if has_baseline else None
    calibrated = policy.calibrated_guard if has_baseline else None
    minimum = 0 if calibrated else threshold
    if guard and not guard.allows_tesseract_score(baseline.confidence):
        return None, "policy_declined"
    if len(candidates) != (2 if policy.input_mode == "agree" else 1) or any(
        len(text_key(reading.text)) < 2
        or not math.isfinite(reading.confidence)
        or reading.confidence < minimum
        or (calibrated is not None and reading.confidence > 100)
        for reading in candidates
    ):
        return None, "low_confidence"
    selected = max(candidates, key=lambda reading: reading.confidence)
    words = {_agreement_key(reading.text) for reading in candidates}
    if len(words) != 1:
        return None, "disagreement"
    if calibrated and text_key(baseline.text) == text_key(selected.text) and any(
        reading.confidence < threshold for reading in candidates
    ):
        return None, "low_confidence"
    if _agreement_key(selected.text) == _agreement_key(baseline.text):
        return None, "same_reading"
    if guard or calibrated:
        edits, fraction = ppocr_replacement_difference(baseline.text, selected.text)
    if guard:
        if edits == 0:
            return None, "formatting_difference"
        if fraction > guard.max_edit_fraction or (edits == 1 and baseline.confidence > guard.single_edit_tesseract_max):
            return None, "replacement_disagreement"
    if has_baseline and policy.character_guard:
        evidence = ppocr_character_evidence(baseline, selected, tesseract_views)
        if evidence is not None and not policy.character_guard.accepts(evidence):
            return None, "character_evidence_weak"
    if calibrated and edits:
        single = calibrated.single
        needs_local_evidence = single.min_character_confidence is not None or single.max_vote_margin is not None
        evidence = ppocr_character_evidence(baseline, selected, tesseract_views) if edits == 1 and needs_local_evidence else None
        if not calibrated.accepts(baseline.confidence, selected.confidence, edits, fraction, evidence):
            return None, "calibrated_evidence_weak"
    return selected, "rescued"


def read_text_with_ppocr(
    original: np.ndarray, enhanced: np.ndarray, engine: Engine | None = None,
    *, ppocr=None, policy: PPOCRPolicy = DEFAULT_PPOCR_POLICY,
) -> RescueRoute:
    """Keep strong Tesseract reads and invoke optional offline PP-OCR on weak ones."""
    start = perf_counter()
    engine = engine or resolve_engine()
    baseline = _read_text_region(original, enhanced, engine, {})
    has_baseline = bool(text_key(baseline.selected.text))
    if has_baseline and baseline.selected.confidence >= MIN_OCR_CONFIDENCE:
        return RescueRoute(baseline, baseline, (), "baseline_confident", 0, 0, perf_counter() - start)
    if engine.language != "eng":
        return RescueRoute(baseline, baseline, (), "unavailable", 0, 0, perf_counter() - start)
    threshold = policy.replacement_confidence if has_baseline else policy.blank_confidence
    guard = policy.replacement_guard if has_baseline else None
    if threshold > 100 or (guard and not guard.allows_tesseract_score(baseline.selected.confidence)):
        return RescueRoute(baseline, baseline, (), "policy_declined", 0, 0, perf_counter() - start)

    from ppocr_recognition import PPOCRUnavailable, default_ppocr

    candidate_start = perf_counter()
    candidates = []
    calls = 0

    def finish(reason, result=baseline):
        now = perf_counter()
        return RescueRoute(baseline, result, tuple(candidates), reason, calls, now - candidate_start, now - start)

    images = {"raw": original, "enhanced": enhanced}
    sources = ("raw", "enhanced") if policy.input_mode == "agree" else (policy.input_mode,)
    if len(sources) == 2 and np.array_equal(to_uint8(original), to_uint8(enhanced)):
        return finish("identical_views")
    try:
        recognizer = ppocr if ppocr is not None else default_ppocr()
        calibrated = policy.calibrated_guard
        with_characters = has_baseline and (
            policy.character_guard is not None
            or (calibrated is not None and calibrated.single.min_character_confidence is not None)
        )
        for source in sources:
            candidates.append(read_ppocr_candidate(
                images[source], recognizer, source, with_characters=with_characters,
            ))
            calls += 1
    except PPOCRUnavailable:
        return finish("model_unavailable")
    except (ValueError, OSError):
        return finish("candidate_error")

    selected, reason = choose_ppocr_candidate(
        baseline.selected, tuple(candidates), policy, tesseract_views=baseline.readings,
    )
    if selected is None:
        return finish(reason)
    selected_image = images[selected.view.removeprefix("ppocr_")]
    evidence = prepare_protected_text_view(rgb_to_gray(selected_image))
    review = len(candidates) == 1 or has_baseline
    result = TextResult(selected, selected, (*baseline.readings, *candidates), len(candidates),
                        review, evidence, perf_counter() - start)
    return finish(reason, result)
