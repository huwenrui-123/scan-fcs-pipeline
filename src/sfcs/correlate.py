"""相关函数。

只做两维的区分，这是扫描数据最容易出错的地方：
- 时间维（跨圈）：同一像素在不同时刻的涨落 → 得到扩散/动力学；
- 空间维（像素间）：同一时刻相邻像素的涨落 → 得到几何/串色信息。

两者绝不混算：像素驻留时间远大于 τD 时，时间维会"塌陷"，
此时跨圈相关只反映静态结构，任何拟合出的 τD 都是表观值。
"""

from __future__ import annotations

import numpy as np


def _pad_norm(tau_index: np.ndarray, n: int) -> np.ndarray:
    return np.maximum(n - tau_index, 1).astype(np.float64)


def acf_fft(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """单通道归一化自相关 G(τ)-1，τ 以采样点为单位。

    返回 g[0..max_lag]，g[0] 含散粒噪声项（≈1/mean），拟合时应丢掉 lag 0。
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    if n < 8:
        raise ValueError("need at least 8 samples")
    mean = x.mean()
    if mean <= 0:
        raise ValueError("channel has zero mean — nothing to correlate")
    dx = x - mean

    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(dx, nfft)
    ac = np.fft.irfft(spec * np.conj(spec), nfft)[:n]
    ac = ac / _pad_norm(np.arange(n), n) / (mean ** 2)

    m = n if max_lag is None else int(min(max_lag, n))
    return ac[:m]


def ccf_fft(x: np.ndarray, y: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """两通道归一化互相关 G(τ)-1（同步，不含时间平移）。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size:
        raise ValueError(f"length mismatch: {x.size} vs {y.size}")
    n = x.size
    mx, my = x.mean(), y.mean()
    if mx <= 0 or my <= 0:
        raise ValueError("channel has zero mean — nothing to correlate")

    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    fx = np.fft.rfft(x - mx, nfft)
    fy = np.fft.rfft(y - my, nfft)
    cc = np.fft.irfft(fx * np.conj(fy), nfft)[:n]
    cc = cc / _pad_norm(np.arange(n), n) / (mx * my)

    m = n if max_lag is None else int(min(max_lag, n))
    return cc[:m]


def stack_acf(stack: np.ndarray, max_lag: int = 200, min_mean: float = 1.0) -> np.ndarray:
    """(时间, 像素) 矩阵 → 逐像素跨时间自相关，再按像素平均。

    只取均值高于 min_mean 的像素，避免把空通道/暗像素的噪声拉进来。
    """
    s = np.asarray(stack, dtype=np.float64)
    out = []
    for j in range(s.shape[1]):
        col = s[:, j]
        if col.mean() < min_mean:
            continue
        out.append(acf_fft(col, max_lag))
    if not out:
        raise ValueError("no pixel above min_mean")
    return np.mean(np.vstack(out), axis=0)


def stack_ccf(
    stack_a: np.ndarray,
    stack_b: np.ndarray,
    max_lag: int = 200,
    min_mean: float = 1.0,
) -> np.ndarray:
    """逐像素跨时间互相关，再按像素平均（要求两通道像素已对齐）。"""
    a = np.asarray(stack_a, dtype=np.float64)
    b = np.asarray(stack_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    out = []
    for j in range(a.shape[1]):
        ca, cb = a[:, j], b[:, j]
        if ca.mean() < min_mean or cb.mean() < min_mean:
            continue
        out.append(ccf_fft(ca, cb, max_lag))
    if not out:
        raise ValueError("no pixel pair above min_mean")
    return np.mean(np.vstack(out), axis=0)


def pixel_acf(stack: np.ndarray, max_shift: int = 5) -> np.ndarray:
    """空间维：同一时刻相邻像素之间的相关（用于判断像素是否互相独立）。"""
    s = np.asarray(stack, dtype=np.float64)
    mean = s.mean()
    if mean <= 0:
        raise ValueError("stack has zero mean")
    out = []
    for k in range(1, max_shift + 1):
        a, b = s[:, :-k], s[:, k:]
        da, db = a - a.mean(), b - b.mean()
        out.append(float((da * db).mean() / (mean ** 2)))
    return np.asarray(out)


def log_bin(tau: np.ndarray, g: np.ndarray, nbins: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """把线性 lag 上的相关按对数分箱，便于对数轴作图与等权拟合。"""
    tau = np.asarray(tau, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if tau.size != g.size:
        raise ValueError("tau and g length mismatch")
    pos = tau > 0
    tau, g = tau[pos], g[pos]
    if tau.size == 0:
        return tau, g
    edges = np.geomspace(tau.min(), tau.max(), nbins + 1)
    idx = np.clip(np.searchsorted(edges, tau) - 1, 0, nbins - 1)
    bt, bg = [], []
    for i in range(nbins):
        m = idx == i
        if m.sum() >= 1:
            bt.append(tau[m].mean())
            bg.append(g[m].mean())
    return np.asarray(bt), np.asarray(bg)
