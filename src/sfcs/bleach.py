"""漂白（及缓慢漂移）校正。

活细胞 / 长采集里，整体亮度随时间单调下降，这一项会直接压进 G(τ)：
表现为"平台 + 秒级慢衰减"，很容易被误读成一群极慢扩散的分子。

校正的难点不在"能不能拉平"，而在**不要顺手把真实涨落也除掉**：
- 用滑动均值时窗长太短 → 把分子涨落当漂白除掉，G0 被压平；
- 时窗太长 → 边缘靠 padding 补，首尾会出现几个百分点的假跳变，
  反过来又给 G(τ) 注入一段假的长时相关。

所以这里默认用**分段均值 + 线性插值**：噪声按 block 长度平均掉，
又没有任何 padding 边界效应。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter


def block_baseline(trace: np.ndarray, n_blocks: int = 50) -> np.ndarray:
    """分段均值 + 线性插值得到的平滑基线（无边界 padding）。"""
    t = np.asarray(trace, dtype=np.float64).ravel()
    n = t.size
    k = int(max(2, min(n_blocks, max(2, n // 10))))
    edges = np.linspace(0, n, k + 1).astype(int)
    centers, means = [], []
    for i in range(k):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            continue
        centers.append((a + b - 1) / 2.0)
        means.append(float(t[a:b].mean()))
    if len(centers) < 2:
        return np.full(n, float(np.mean(t)) if n else 1.0)
    return np.interp(np.arange(n), np.asarray(centers), np.asarray(means))


def _floor(baseline: np.ndarray) -> np.ndarray:
    b = np.asarray(baseline, dtype=np.float64)
    f = np.percentile(b, 5)
    if f <= 0:
        f = max(np.median(b) * 1e-3, 1e-9)
    return np.clip(b, f, None)


def correct_bleach(
    trace: np.ndarray,
    method: str = "block",
    n_blocks: int = 50,
    poly_order: int = 2,
) -> np.ndarray:
    """把一条强度轨迹的慢趋势除掉，返回校正因子（均值≈1）。

    Parameters
    ----------
    trace : np.ndarray
        逐圈（或逐采样点）的总计数 / 均值轨迹。
    method : {'block', 'median', 'poly', 'none'}
        block：分段均值 + 插值，默认，无边界伪影；
        median：滑动中值，抗 burst 更强，边缘略钝；
        poly：低阶多项式，仅当漂白确为单调平滑时使用；
        none：不校正。
    n_blocks : int
        分段数。经验值 30–100：太少跟不上漂白，太多把涨落抹掉。
    """
    t = np.asarray(trace, dtype=np.float64).ravel()
    if method == "none" or t.size < 8:
        return np.ones_like(t)

    if method == "block":
        baseline = block_baseline(t, n_blocks)
    elif method == "median":
        w = int(max(5, t.size // 20 * 2 + 1))
        baseline = median_filter(t, size=w, mode="nearest")
    elif method == "poly":
        x = np.linspace(-1.0, 1.0, t.size)
        keep = np.isfinite(t)
        coeffs = np.polyfit(x[keep], t[keep], deg=int(poly_order))
        baseline = np.polyval(coeffs, x)
    else:
        raise ValueError(f"unknown bleach method: {method}")

    # 关键：因子必须是**平滑**的，用 baseline 自己归一，而不是用逐点的 t。
    # 写成 t / baseline 会把该时间点的泊松噪声乘回去（2.5% 量级的共模噪声），
    # G0 会虚高、负对照会被判成"有信号"。
    b = _floor(baseline)
    return float(b.mean()) / b


def correct_stack(
    stack: np.ndarray,
    method: str = "block",
    n_blocks: int = 50,
    use_global: bool = True,
) -> np.ndarray:
    """对 (时间, 像素) 矩阵做漂白校正。

    use_global=True 时用全视场总计数估计漂白轨迹，再按比例作用到每个像素：
    单像素计数少、噪声大，各自估趋势容易把真实涨落一起除掉。
    """
    s = np.asarray(stack, dtype=np.float64)
    trace = s.sum(axis=1) if use_global else s.mean(axis=1)
    factor = correct_bleach(trace, method=method, n_blocks=n_blocks)
    return s * factor[:, None]
