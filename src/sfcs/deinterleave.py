"""双边（往返）扫描解交织。

线扫描振镜一去一回都在采样，所以采集流里一个"圈"其实包含两条线：
正扫那一行，和回扫那一行。回扫行的空间顺序是反的，通常还带有
约 1 px 的横向错位和几个百分点的增益差。

不拆的后果：同一个像素列里混进了两个不同的物理位置，自相关在 lag=1
会出现纯几何来源的伪影，且统计上只用到一半有效信号。
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class Deinterleaved:
    """解交织结果。"""

    forward: np.ndarray      # (n_cycles, ppc) 正扫
    backward: np.ndarray     # (n_cycles, ppc) 回扫，已反向、已对齐、已归一
    gain: float              # 回扫相对正扫的幅度增益（已除掉）
    shift: int               # 对齐时用到的像素位移

    @property
    def stack(self) -> np.ndarray:
        """按采集时序拼回 (2*n_cycles, ppc)，每行是一个时刻的整条线。"""
        n, ppc = self.forward.shape
        out = np.empty((n * 2, ppc), dtype=np.float64)
        out[0::2] = self.forward
        out[1::2] = self.backward
        return out

    def series(self, pixel: int) -> np.ndarray:
        """取单个像素的时间序列（半圈为一步）。"""
        return self.stack[:, pixel]


def estimate_gain(counts: np.ndarray, points_per_cycle: int = 10) -> float:
    """用中位幅度比估计回扫/正扫的增益差。"""
    ppc = points_per_cycle
    arr = _to_lines(counts, ppc)
    fwd = arr[:, :ppc].mean(axis=1)
    bwd = arr[:, ppc:].mean(axis=1)
    ok = bwd > 0
    if ok.sum() < 10:
        return 1.0
    return float(np.median(fwd[ok]) / np.median(bwd[ok]))


def _to_lines(counts: np.ndarray, ppc: int) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64).ravel()
    step = 2 * ppc
    n = counts.size // step
    if n < 2:
        raise ValueError(
            f"need at least 2 full bidirectional cycles ({step} samples each), "
            f"got {counts.size} samples"
        )
    return counts[: n * step].reshape(n, step)


def deinterleave(
    counts: np.ndarray,
    points_per_cycle: int = 10,
    shift: int = 1,
    gain: float | None = None,
) -> Deinterleaved:
    """拆正扫/回扫两流。

    Parameters
    ----------
    counts : np.ndarray
        原始采样流，长度应为 2 * points_per_cycle * n_cycles。
    points_per_cycle : int
        每一条线上的像素数（不是一往返的采样数）。
    shift : int
        回扫行相对正扫行的像素错位；正负号取决于振镜与采样方向，需用同一
        批次数据自检（见 docs/pitfalls.md 第 2 条）。
    gain : float, optional
        已知增益比时直接给；缺省用中位幅度比估计。
    """
    ppc = int(points_per_cycle)
    arr = _to_lines(counts, ppc)

    forward = arr[:, :ppc].copy()
    # 回扫：空间顺序反向
    backward = arr[:, ppc:][:, ::-1].copy()

    if shift:
        backward = np.roll(backward, shift, axis=1)

    g = estimate_gain(counts, ppc) if gain is None else float(gain)
    if not np.isfinite(g) or g <= 0:
        g = 1.0
    backward = backward * g

    return Deinterleaved(forward=forward, backward=backward, gain=g, shift=int(shift))
