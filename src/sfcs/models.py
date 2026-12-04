"""相关函数模型。

命名约定：g2d / g3d 指扩散维度，不是"二维高斯"；
所有模型返回的都是 G(τ)-1，不含 lag 0 的散粒项。
"""

from __future__ import annotations

import numpy as np

MODELS: dict[str, dict] = {}


def register(name: str, pnames: tuple[str, ...]):
    def deco(fn):
        MODELS[name] = {"func": fn, "pnames": pnames}
        return fn
    return deco


@register("exp", ("g0", "tau"))
def exp_decay(tau, g0, tau_c):
    """单指数：像素独立、时间维被平均后的经验形态。"""
    return g0 * np.exp(-tau / tau_c)


@register("g2d", ("g0", "td"))
def g2d_single(tau, g0, td):
    """二维单组分扩散（膜上自由扩散的标准形式）。"""
    return g0 / (1.0 + tau / td)


@register("g2d_double", ("g0", "frac", "td1", "td2"))
def g2d_double(tau, g0, frac, td1, td2):
    """二维双组分：快/慢两个可移动池。"""
    return g0 * (frac / (1.0 + tau / td1) + (1.0 - frac) / (1.0 + tau / td2))


@register("g3d", ("g0", "td", "s"))
def g3d_single(tau, g0, td, s):
    """三维单组分扩散，s = w_z / w_xy（体积比）。"""
    return g0 / ((1.0 + tau / td) * np.sqrt(1.0 + tau / (s * s * td)))


@register("g2d_triplet", ("g0", "td", "T", "tT"))
def g2d_triplet(tau, g0, td, T, tT):
    """二维扩散 + 三重态。tT 太接近采样间隔时，拟合出的"三重态"多半是
    检测器 afterpulsing，不要当光物理结论。"""
    triplet = (1.0 - T + T * np.exp(-tau / tT)) / (1.0 - T)
    return g0 / (1.0 + tau / td) * triplet


def default_p0(name: str, tau: np.ndarray, g: np.ndarray) -> list[float]:
    """用曲线自身的幅度和半高位置给初值，比固定常数稳。"""
    tau = np.asarray(tau, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    ok = np.isfinite(g) & (tau > 0)
    tau, g = tau[ok], g[ok]
    g0 = float(np.nanmax(g))
    half = g0 / 2.0
    idx = np.argmin(np.abs(g - half)) if g.size else 0
    td = float(tau[min(idx, tau.size - 1)])
    p = MODELS[name]["pnames"]

    if name == "exp":
        return [g0, td]
    if name == "g2d":
        return [g0, td]
    if name == "g2d_double":
        return [g0, 0.5, td * 0.2, td]
    if name == "g3d":
        return [g0, td, 5.0]
    if name == "g2d_triplet":
        return [g0, td, 0.2, tau.min() if tau.size else 1e-6]
    raise KeyError(name)


def default_bounds(name: str, tau: np.ndarray) -> tuple[list[float], list[float]]:
    tmin = float(np.min(tau[tau > 0])) if np.any(tau > 0) else 1e-9
    tmax = float(np.max(tau)) * 10.0
    lo, hi = [], []
    for p in MODELS[name]["pnames"]:
        if p == "g0":
            lo.append(0.0); hi.append(10.0)
        elif p in ("td", "td1", "td2", "tau"):
            lo.append(tmin * 0.5); hi.append(tmax)
        elif p == "frac":
            lo.append(0.0); hi.append(1.0)
        elif p == "s":
            lo.append(0.2); hi.append(50.0)
        elif p == "T":
            lo.append(0.0); hi.append(0.95)
        elif p == "tT":
            lo.append(tmin * 0.1); hi.append(tmax)
        else:
            lo.append(-np.inf); hi.append(np.inf)
    return lo, hi
