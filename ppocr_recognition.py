"""Offline English PP-OCRv5 Mobile line recognition on ONNX Runtime CPU."""

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image


MODEL_REVISION = "3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b"
MODEL_SOURCE = f"https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/resolve/{MODEL_REVISION}"
MODEL_SHA256 = "b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f"
CONFIG_SHA256 = "27e91d0582f40168aa218303c76e184bc78fa7a5d105aad0cfbad8458b441067"
MODEL_FILES = {"inference.onnx": MODEL_SHA256, "inference.yml": CONFIG_SHA256}
MODEL_HEIGHT = 48
MIN_MODEL_WIDTH = 320
MAX_MODEL_WIDTH = 3200


class PPOCRUnavailable(RuntimeError):
    """Local PP-OCR assets or the runtime are unavailable."""


def model_directory() -> Path:
    override = os.environ.get("RETINEX_PPOCR_DIR")
    if override:
        return Path(override).expanduser()
    local_app_data = os.environ.get("LOCALAPPDATA")
    app_cache = Path(local_app_data) if local_app_data else Path.home() / ".cache"
    return app_cache / "RetinexStudio" / "ppocr-en-v5"


def _verified_bytes(directory: Path, filename: str) -> bytes:
    try:
        content = (directory / filename).read_bytes()
    except OSError as error:
        raise PPOCRUnavailable("找不到本地 PP-OCR 权重。可运行 prepare_ppocr.py 安装。") from error
    if hashlib.sha256(content).hexdigest() != MODEL_FILES[filename]:
        raise PPOCRUnavailable("本地 PP-OCR 文件校验失败。可重新运行 prepare_ppocr.py 安装。")
    return content


def _characters(config: bytes) -> tuple[str, ...]:
    # The pinned export ends in a two-space-indented list of single characters.
    # Handle YAML single quotes, including the uniquely escaped apostrophe.
    _, header, tail = config.decode("utf-8").partition("  character_dict:\n")
    if not header:
        raise PPOCRUnavailable("PP-OCR 字典格式不匹配。")
    characters = []
    for line in tail.splitlines():
        if not line.startswith("  - "):
            raise PPOCRUnavailable("PP-OCR 字典格式不匹配。")
        value = line[4:]
        if value.startswith("'") and value.endswith("'") and len(value) > 1:
            value = value[1:-1].replace("''", "'")
        if len(value) != 1:
            raise PPOCRUnavailable("PP-OCR 字典字符无效。")
        characters.append(value)
    if len(characters) != 436 or len(set(characters)) != 436 or " " in characters:
        raise PPOCRUnavailable("PP-OCR 字典与模型输出不匹配。")
    # CTCLabelDecode prepends blank and appends the space character.
    return ("", *characters, " ")


@lru_cache(maxsize=2)
def _load_engine(directory: Path):
    config = _verified_bytes(directory, "inference.yml")
    model = _verified_bytes(directory, "inference.onnx")
    characters = _characters(config)
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as error:
        raise PPOCRUnavailable("无法加载 ONNX Runtime。可安装 requirements-ppocr.txt。") from error

    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    except Exception as error:
        raise PPOCRUnavailable("PP-OCR 的 CPU 模型无法启动。") from error
    if session.get_providers() != ["CPUExecutionProvider"] or session.get_outputs()[0].shape[-1] != len(characters):
        raise PPOCRUnavailable("PP-OCR 的推理设备或输出词表不匹配。")
    return session, session.get_inputs()[0].name, characters


def _input_tensor(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            image = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
        image = Image.fromarray(image)
    image = image.convert("RGB")
    scaled_width = min(MAX_MODEL_WIDTH, ceil(image.width * MODEL_HEIGHT / image.height))
    scaled = image.resize((scaled_width, MODEL_HEIGHT), Image.Resampling.BILINEAR)
    # The model expects BGR channels and [-1, 1] normalization, with zero right padding.
    bgr = np.asarray(scaled, dtype=np.float32)[..., ::-1]
    tensor = np.zeros((1, 3, MODEL_HEIGHT, max(MIN_MODEL_WIDTH, scaled_width)), dtype=np.float32)
    tensor[0, :, :, :scaled_width] = np.transpose(bgr, (2, 0, 1)) / 127.5 - 1.0
    return tensor


def _decode_ctc(
    probabilities: np.ndarray, characters: tuple[str, ...], *, with_characters: bool = False,
) -> tuple[str, float, tuple[float, ...]]:
    tokens = np.argmax(probabilities, axis=1)
    keep = tokens != 0
    keep[1:] &= tokens[1:] != tokens[:-1]
    positions = np.flatnonzero(keep)
    labels = tokens[positions]
    pieces = tuple(characters[label] for label in labels)
    raw_text = "".join(pieces)
    text = raw_text.strip()
    if not text:
        return "", 0.0, ()
    # Preserve the original line score from the first frame of each emitted token.
    score = float(probabilities[positions, labels].mean() * 100)
    if not with_characters:
        return text, score, ()
    # Blank frames split runs, including two runs of the same character.
    run_starts = np.r_[0, np.flatnonzero(tokens[1:] != tokens[:-1]) + 1]
    frame_scores = probabilities[np.arange(tokens.size), tokens]
    peaks = np.maximum.reduceat(frame_scores, run_starts)[tokens[run_starts] != 0]
    character_scores = tuple(
        float(peak) * 100 for piece, peak in zip(pieces, peaks, strict=True) for _ in piece
    )
    start = len(raw_text) - len(raw_text.lstrip())
    return text, score, character_scores[start:start + len(text)]


def _ctc_reading(probabilities: np.ndarray, characters: tuple[str, ...]) -> tuple[str, float]:
    text, score, _ = _decode_ctc(probabilities, characters)
    return text, score


@dataclass(frozen=True)
class PPOCR:
    directory: Path

    def _infer(self, image: Image.Image | np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
        session, input_name, characters = _load_engine(self.directory.resolve())
        tensor = _input_tensor(image)
        try:
            probabilities = session.run(None, {input_name: tensor})[0][0]
        except Exception as error:
            raise PPOCRUnavailable("PP-OCR 无法识读此选区。") from error
        return probabilities, characters

    def __call__(self, image: Image.Image | np.ndarray) -> tuple[str, float]:
        return _ctc_reading(*self._infer(image))

    def with_characters(self, image: Image.Image | np.ndarray) -> tuple[str, float, tuple[float, ...]]:
        """Return the reading and the CTC run peak for each character on one pass."""
        return _decode_ctc(*self._infer(image), with_characters=True)


def default_ppocr() -> PPOCR:
    """Return a recognizer that loads its model only when called."""
    return PPOCR(model_directory())
