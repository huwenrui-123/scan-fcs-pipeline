"""数据可用性判定。

核心判据只有一条：**涨落是否超过散粒噪声**。

对一串计数 x，Fano 因子 F = var(x)/mean(x)。纯泊松过程 F = 1；
有分子数涨落时 F > 1，超出部分就是信号：

    q = F - 1  ≈  ε   （每个分子在每个采样间隔内被收到的光子数）

两个推论，也是我最初判错的地方：
1. q 与浓度无关。加浓度会同时抬高信号与噪声，q 基本不动；
   要抬 q 只能加长驻留时间、降低扫描速度，或换更亮的标记。
2. 分子数 G0 = q / mean。所以"涨落很大"不等于"分子很多"。

阈值（经验，来自 8 nM 量子点与膜蛋白两套体系）：
    q >= 0.30        可用，可以尝试定量 τD
    0.10 <= q < 0.30 边缘，只给量级
    q < 0.10         散粒噪声主导，拟合出的 τD 不要写进结论

注意：Fano 必须在**去趋势之后**算。直接用原始轨迹算，漂白造成的单调
下降会被当成涨落，q 会被系统性抬高——合成数据里能把纯泊松样本的 q
从 0 抬到 1 以上，足以把一份废数据判成"可用"。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d


def detrend(counts: np.ndarray, window: int | None = None) -> tuple[np.ndarray, float]:
    """去掉缓慢趋势但保留计数单位。

    返回 (去趋势后的计数, 基线均值)。窗口默认取总长的 1/10：
    远大于扩散相关时间，又足以跟上漂白。
    """
    x = np.asarray(counts, dtype=np.float64).ravel()
    n = x.size
    w = int(window) if window else max(9, n // 10)
    w = max(3, min(w, n))
    baseline = uniform_filter1d(x, size=w, mode="nearest")
    mean_level = float(np.mean(baseline))
    return x - baseline + mean_level, mean_level


def fano_factor(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    m = x.mean()
    if m <= 0:
        return float("nan")
    return float(x.var(ddof=1) / m)


def q_factor(x: np.ndarray) -> float:
    """q = Fano - 1，扣除泊松基线后的相对涨落幅度。"""
    return float(fano_factor(x) - 1.0)


def shot_floor(mean_counts: float) -> float:
    """散粒噪声对 G(0) 的贡献下限：1/<n>。"""
    if mean_counts <= 0:
        return float("inf")
    return 1.0 / float(mean_counts)


def verdict(q: float, q_min: float = 0.30, q_marginal: float = 0.10) -> str:
    if not np.isfinite(q):
        return "invalid"
    if q >= q_min:
        return "usable"
    if q >= q_marginal:
        return "marginal"
    return "shot-noise limited"


def assess(
    counts: np.ndarray,
    label: str = "",
    cycle_period: float = 1e-3,
    q_min: float = 0.30,
    q_marginal: float = 0.10,
    detrend_window: int | None = None,
) -> dict:
    """对一条计数序列（建议是单像素跨圈序列）给出可用性判定。

    Parameters
    ----------
    counts : np.ndarray
        计数序列。用单像素跨圈序列最接近 FCS 的统计含义；
        整场求和会把空间涨落折进来，q 会虚高。
    cycle_period : float
        一个采样点的时长（秒），仅用于回报时间分辨率。
    """
    x = np.asarray(counts, dtype=np.float64).ravel()
    flat, level = detrend(x, detrend_window)
    f = fano_factor(flat)
    q = f - 1.0
    floor = shot_floor(level)
    g0_est = q / level if level > 0 else float("nan")
    return {
        "label": label,
        "n": int(x.size),
        "mean": level,
        "fano": f,
        "q": q,
        "g0_est": g0_est,
        "shot_floor": floor,
        "dwell_s": cycle_period,
        "verdict": verdict(q, q_min, q_marginal),
    }


def assess_stack(stack: np.ndarray, cycle_period: float = 1e-3, **kw) -> list[dict]:
    """对 (时间, 像素) 矩阵逐像素判定，返回列表。"""
    s = np.asarray(stack, dtype=np.float64)
    return [
        assess(s[:, j], label=f"px{j}", cycle_period=cycle_period, **kw)
        for j in range(s.shape[1])
    ]


def time_collapse_ratio(tau_d: float, dwell: float) -> float:
    """τD / 采样间隔。小于 1 时时间维已经塌陷，跨圈相关不能用于定量 τD。"""
    if dwell <= 0:
        return float("inf")
    return float(tau_d / dwell)
