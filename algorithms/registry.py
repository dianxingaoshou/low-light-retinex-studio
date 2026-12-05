"""One parameter schema and execution entry point for the desktop app and CLI."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .adaptive import enhance_adaptive
from .color import gray_to_rgb
from .exposure_correction import enhance_cnn, enhance_constrained_cnn, enhance_rule
from .fusion import (
    enhance_auto, enhance_local_cnn, enhance_local_relight, enhance_local_rule, enhance_split_chroma, enhance_unified,
)
from .histogram import apply_luminance_map, clahe, equalize_histogram, gamma_correction
from .proposed import StageCache, enhance_retinex
from .retinex import multiscale_retinex


@dataclass(frozen=True)
class Number:
    key: str
    label: str
    default: int | float
    minimum: int | float
    maximum: int | float
    step: int | float
    hint: str = ""

    def validate(self, value: object) -> int | float:
        if type(value) not in (int, float) or not self.minimum <= value <= self.maximum:
            raise ValueError(f"{self.label}的取值范围为 {self.minimum} 到 {self.maximum}")
        if isinstance(self.default, int):
            if value != int(value):
                raise ValueError(f"{self.label}必须为整数")
            return int(value)
        return float(value)


@dataclass(frozen=True)
class Choice:
    key: str
    label: str
    default: str
    options: tuple[tuple[str, str], ...]
    hint: str = ""

    def validate(self, value: object) -> str:
        if not isinstance(value, str) or value not in dict(self.options):
            raise ValueError(f"{self.label}的选项无效")
        return value


Parameter = Number | Choice
ParameterGroups = tuple[tuple[str, tuple[Parameter, ...]], ...]


@dataclass(frozen=True)
class Algorithm:
    name: str
    groups: ParameterGroups
    process: Callable


def _he(image, params, scale, cache):
    return apply_luminance_map(image, equalize_histogram), {}


def _clahe(image, params, scale, cache):
    return apply_luminance_map(image, clahe, params["grid"], params["clip_limit"]), {}


def _gamma(image, params, scale, cache):
    return gamma_correction(image, params["gamma"]), {}


def _ssr(image, params, scale, cache):
    return multiscale_retinex(image, (max(0.5, params["sigma"] * scale),)), {}


def _msr(image, params, scale, cache):
    sigmas = tuple(max(0.5, params[key] * scale) for key in ("sigma_small", "sigma_medium", "sigma_large"))
    return multiscale_retinex(image, sigmas), {}


def _msrcr(image, params, scale, cache):
    sigmas = tuple(max(0.5, params[key] * scale) for key in ("sigma_small", "sigma_medium", "sigma_large"))
    return multiscale_retinex(image, sigmas, color_restoration=True), {}


ON_OFF = (("off", "关闭"), ("on", "开启"))
DEFAULT_ALGORITHM = "adaptive"
DEFAULT_APP_ALGORITHM = "auto"
ADAPTIVE_PARAMETERS = (
    ("曝光与高光", (
        Number("target", "目标亮度", 0.5, 0.1, 0.85, 0.01, "中间调锚点的目标值，高光较亮时会自动降低。"),
        Number("max_gain", "增益上限", 20.0, 1.0, 32.0, 0.1),
        Number("highlight_protection", "高光保护", 0.85, 0.0, 1.0, 0.01, "已有亮部越强，整体提亮越克制。"),
        Number("local_adaptation", "局部补光", 0.85, 0.0, 1.0, 0.01, "在已有亮部的场景中，为较暗的邻域补光。"),
    )),
    ("噪声与颜色", (
        Number("denoise_strength", "去噪强度", 1.0, 0.0, 2.0, 0.05, "根据局部噪声和增益调整亮度与色度的去噪比例。"),
        Number("saturation", "饱和度补偿", 0.0, 0.0, 0.6, 0.01, "按噪声水平限制补偿，并对超出色域的颜色保色相压缩。"),
    )),
)
EXPOSURE_PARAMETERS = (
    ("曝光校正", (
        Number("correction_strength", "校正强度", 1.0, 0.0, 1.0, 0.01,
               "0 使用自适应 Retinex 的原始增益，1 应用完整曝光校正。"),
    )),
) + ADAPTIVE_PARAMETERS
FUSION_PARAMETERS = (
    ("自动融合", (
        Number("fusion_strength", "融合强度", 1.0, 0.0, 1.0, 0.01,
               "按图像特征调节曝光校正与暗部去噪。1 使用完整融合，0 还原自适应 Retinex。"),
    )),
) + ADAPTIVE_PARAMETERS
REGIONAL_PARAMETERS = (
    ("区域去噪与细节保护", (
        Number("regional_strength", "区域调节强度", 1.0, 0.0, 1.0, 0.05,
               "按区域调节亮度和彩噪平滑；0 恢复原自动融合输出。"),
    )),
) + FUSION_PARAMETERS
SPLIT_PARAMETERS = (
    ("亮度与色度分离去噪", (
        Number("chroma_strength", "独立彩噪抑制", 1.0, 0.0, 1.0, 0.05,
               "提高彩噪较重处的色度平滑。0 还原区域 CNN；亮度去噪和曝光保持一致。"),
    )),
) + REGIONAL_PARAMETERS
RELIGHT_PARAMETERS = (
    ("选择性补光与白平衡", (
        Number("relight_strength", "正常曝光保护", 1.0, 0.0, 1.0, 0.05,
               "减少已经有足够光照的区域的补光与平滑。0 恢复融合版的全量处理。"),
        Number("white_balance_strength", "局部白平衡", 0.65, 0.0, 1.0, 0.05,
               "用可靠的浅色表面估计局部偏色。0 保留当前白平衡。"),
    )),
) + SPLIT_PARAMETERS
PROPOSED_PARAMETERS = (
    ("光照估计", (
        Number("radius_small", "小尺度半径", 8, 1, 128, 1),
        Number("radius_medium", "中尺度半径", 32, 1, 128, 1),
        Number("radius_large", "大尺度半径", 64, 1, 128, 1),
        Number("epsilon", "引导正则 ε", 0.01, 0.001, 0.1, 0.001, "数值越大，光照估计越平滑。"),
    )),
    ("亮度与增益", (
        Number("target", "目标亮度", 0.5, 0.1, 0.85, 0.01, "用于计算全局伽马，再按局部光照调整。"),
        Number("max_gain", "增益上限", 6.0, 1.0, 10.0, 0.1),
        Choice("smooth_gain", "平滑增益图", "off", ON_OFF),
    )),
    ("增益感知去噪", (
        Choice("denoiser", "滤波器", "bilateral", (("bilateral", "双边滤波"), ("nlm", "非局部均值 NLM"), ("none", "关闭去噪"))),
        Choice("denoise_mode", "强度策略", "mix", (("mix", "弱 / 强混合"), ("continuous", "连续强度"))),
        Number("beta", "强度指数 β", 1.0, 0.5, 1.5, 0.05, "连续模式下，用增益的 β 次方调节滤波强度。"),
        Choice("noise_adaptive", "估计噪声水平", "off", ON_OFF, "根据平坦区域的局部方差调整基础强度。"),
    )),
    ("颜色与细节", (
        Number("saturation", "饱和度补偿", 0.3, 0.0, 0.6, 0.01),
        Number("sharpening", "锐化强度", 0.0, 0.0, 0.8, 0.01, "0 表示关闭。"),
    )),
)
MSR_PARAMETERS = (("高斯尺度", (
    Number("sigma_small", "小尺度 σ", 15, 1, 300, 1),
    Number("sigma_medium", "中尺度 σ", 80, 1, 300, 1),
    Number("sigma_large", "大尺度 σ", 250, 1, 300, 1),
)),)

AUTO_PARAMETERS = (("自动调节", (
    Number("auto_strength", "整体强度", 1.0, 0.0, 1.0, 0.05,
           "自动调整补光、去噪与白平衡。0 显示原图，1 使用完整自动增强。"),
)),)

ALGORITHMS = {
    DEFAULT_APP_ALGORITHM: Algorithm("自动增强", AUTO_PARAMETERS, enhance_auto),
    DEFAULT_ALGORITHM: Algorithm("自适应 Retinex · 优化版", ADAPTIVE_PARAMETERS, enhance_adaptive),
    "adaptive_unified": Algorithm("自适应 Retinex · 自动融合", FUSION_PARAMETERS, enhance_unified),
    "unified_local_rule": Algorithm("自动融合 · 区域规则去噪", REGIONAL_PARAMETERS, enhance_local_rule),
    "unified_local_cnn": Algorithm("自动融合 · 区域 CNN 去噪", REGIONAL_PARAMETERS, enhance_local_cnn),
    "unified_split_chroma": Algorithm("自动融合 · 亮度色度分离去噪", SPLIT_PARAMETERS, enhance_split_chroma),
    "unified_local_relight": Algorithm("自动融合 · 选择性补光与白平衡", RELIGHT_PARAMETERS, enhance_local_relight),
    "exposure_rule": Algorithm("规则曝光校正 · Retinex", EXPOSURE_PARAMETERS, enhance_rule),
    "exposure_cnn": Algorithm("轻量 CNN 曝光校正 · Retinex", EXPOSURE_PARAMETERS, enhance_cnn),
    "constrained_cnn": Algorithm("规则约束 CNN · Retinex", EXPOSURE_PARAMETERS, enhance_constrained_cnn),
    "proposed": Algorithm("改进 Retinex · 初版", PROPOSED_PARAMETERS, enhance_retinex),
    "he": Algorithm("HE 直方图均衡", (), _he),
    "clahe": Algorithm("CLAHE 局部均衡", (("分块对比度", (
        Number("grid", "每轴分块数", 8, 2, 16, 1),
        Number("clip_limit", "对比度限制", 2.0, 0.5, 8.0, 0.1),
    )),), _clahe),
    "gamma": Algorithm("Gamma 伽马校正", (("亮度曲线", (
        Number("gamma", "伽马 γ", 0.5, 0.1, 3.0, 0.01),
    )),), _gamma),
    "ssr": Algorithm("SSR 单尺度 Retinex", (("高斯尺度", (
        Number("sigma", "标准差 σ", 80, 1, 300, 1),
    )),), _ssr),
    "msr": Algorithm("MSR 多尺度 Retinex", MSR_PARAMETERS, _msr),
    "msrcr": Algorithm("MSRCR 色彩恢复", MSR_PARAMETERS, _msrcr),
}


def resolve_parameters(algorithm: str, supplied: Mapping | None = None) -> dict:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"未知算法 {algorithm}")
    supplied = {} if supplied is None else supplied
    if not isinstance(supplied, Mapping):
        raise ValueError("参数必须为键值对象")
    specs = {field.key: field for _, fields in ALGORITHMS[algorithm].groups for field in fields}
    for key in supplied:
        if key not in specs:
            raise ValueError(f"未知参数 {key}")
    params = {key: field.validate(supplied.get(key, field.default)) for key, field in specs.items()}
    keys = ("radius_small", "radius_medium", "radius_large") if algorithm == "proposed" else (
        "sigma_small", "sigma_medium", "sigma_large"
    )
    if keys[0] in params and not params[keys[0]] <= params[keys[1]] <= params[keys[2]]:
        raise ValueError("滤波尺度需满足小尺度 ≤ 中尺度 ≤ 大尺度")
    return params


def normalize_rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 2:
        image = gray_to_rgb(image)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("图像必须为非空灰度或 RGB 数组")
    if image.dtype.kind == "u":
        return np.ascontiguousarray(image.astype(np.float32) / np.float32(np.iinfo(image.dtype).max))
    if image.dtype.kind != "f" or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("浮点图像的像素必须位于 [0, 1]")
    return np.ascontiguousarray(image, dtype=np.float32)


def enhance(
    image: np.ndarray,
    algorithm: str = DEFAULT_ALGORITHM,
    params: Mapping | None = None,
    *,
    scale: float = 1.0,
    cache: StageCache | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    """Return a normalized RGB result and its available processing intermediates."""
    values = resolve_parameters(algorithm, params)
    if not isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("图像缩放比例必须大于 0 且小于或等于 1")
    image = normalize_rgb(image)
    if cache is None or cache.image is not image:
        cache = StageCache(image)
    return ALGORITHMS[algorithm].process(image, values, scale, cache)
