"""重采样与格式转换。

目标统一为 16kHz / 单声道 / float32（送入 VAD 前再转 int16）。

为什么不直接要求设备以 16k 打开：
WASAPI 共享模式下设备只接受其混音格式（通常 48k），强行指定会打开失败。
所以策略是「按设备原生格式采，自己换算」，代价是每帧一次卷积，成本可忽略。

降采样必须带抗混叠滤波，否则 8k 以上的能量会折叠进语音频带，直接拉低识别率。
安装 soxr 时走 soxr，否则用窗函数 sinc 低通 + 线性插值（零额外依赖）。
"""

from __future__ import annotations

import numpy as np

_TARGET_SR = 16000

try:  # 可选依赖
    import soxr as _soxr  # type: ignore
except Exception:  # pragma: no cover
    _soxr = None

_FIR_CACHE: dict[tuple[float, int], np.ndarray] = {}


def _fir_coeffs(ratio: float, taps: int = 63) -> np.ndarray:
    key = (round(ratio, 6), taps)
    cached = _FIR_CACHE.get(key)
    if cached is not None:
        return cached
    cutoff = 0.45 * min(1.0, ratio)          # 归一化到输入奈奎斯特
    n = np.arange(taps, dtype=np.float64) - (taps - 1) / 2.0
    h = 2.0 * cutoff * np.sinc(2.0 * cutoff * n) * np.hamming(taps)
    total = h.sum()
    if total:
        h /= total
    h = h.astype(np.float32)
    _FIR_CACHE[key] = h
    return h


def resample(x: np.ndarray, sr_in: int, sr_out: int = _TARGET_SR) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0 or sr_in == sr_out:
        return x
    if _soxr is not None:
        try:
            return np.asarray(_soxr.resample(x, sr_in, sr_out), dtype=np.float32)
        except Exception:
            pass
    ratio = sr_out / float(sr_in)
    if ratio < 1.0:
        x = np.convolve(x, _fir_coeffs(ratio), mode="same").astype(np.float32)
    new_len = int(round(x.size * ratio))
    if new_len <= 0:
        return np.zeros(0, dtype=np.float32)
    src_idx = np.linspace(0.0, x.size - 1, new_len, dtype=np.float64)
    return np.interp(src_idx, np.arange(x.size, dtype=np.float64), x).astype(np.float32)


def downmix(samples: np.ndarray, channels: int) -> np.ndarray:
    """交错的多声道 → 单声道（取平均，避免只取左声道丢掉对侧声音）。"""
    if channels <= 1:
        return samples.reshape(-1)
    usable = (samples.size // channels) * channels
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    return samples[:usable].reshape(-1, channels).mean(axis=1).astype(np.float32)


def float32_to_int16(samples: np.ndarray) -> np.ndarray:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def int16_to_float32(data: bytes | np.ndarray) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.int16) if isinstance(data, bytes) else data
    return (arr.astype(np.float32) / 32768.0)


def rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def db(x: float, floor: float = -70.0) -> float:
    if x <= 1e-9:
        return floor
    return max(floor, 20.0 * float(np.log10(x)))
