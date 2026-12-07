"""Low-light image enhancement methods for the desktop app and CLI."""

from .registry import ALGORITHMS, DEFAULT_ALGORITHM, DEFAULT_APP_ALGORITHM, enhance, resolve_parameters

SYSTEM_TITLE = "基于自适应Retinex与轻量 CNN 的低照度图像增强及离线文字识读系统"

__all__ = ["ALGORITHMS", "DEFAULT_ALGORITHM", "DEFAULT_APP_ALGORITHM", "SYSTEM_TITLE", "enhance", "resolve_parameters"]
