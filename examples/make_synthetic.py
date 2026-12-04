"""生成带 ground truth 的合成数据。

目的不是"造一条好看的曲线"，而是造一份**知道答案**的数据：
已知 G0、已知 τ、已知漂白幅度、已知双边增益差与错位，
还有一份纯泊松的阴性对照（真答案 q = 0）。

有了它，管线每一步都可以被检验：如果解交织写错、漂白校正过头、
时间基取错，回收到的 τ 就会明显偏离真值——这比"图看起来对"可靠得多。
"""

from __future__ import annotations

import json
import os

import numpy as np


def _ou(n_cycles: int, n_px: int, g0: float, tau_cycles: float, rng) -> np.ndarray:
    """平稳 OU 过程：方差 = g0，相关时间 = tau_cycles（以圈为单位）。"""
    a = np.exp(-1.0 / max(tau_cycles, 1e-6))
    innov = np.sqrt(g0 * (1.0 - a * a))
    e = np.empty((n_cycles, n_px), dtype=np.float64)
    e[0] = rng.normal(0.0, np.sqrt(g0), n_px)
    noise = rng.normal(0.0, 1.0, (n_cycles, n_px)) * innov
    for t in range(1, n_cycles):
        e[t] = a * e[t - 1] + noise[t]
    return e


def simulate(
    n_cycles: int = 20000,
    points_per_cycle: int = 10,
    mean_counts: float = 180.0,
    g0: float = 0.02,
    tau_cycles: float = 5.0,
    bleach_fraction: float = 0.25,
    backward_gain: float = 1.15,
    backward_shift: int = 1,
    shared_fraction: float = 0.6,
    red_ratio: float = 0.45,
    cycle_period: float = 2e-3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """返回 (绿通道流, 红通道流, 真值字典)。两通道均为双边交织后的采样流。"""
    rng = np.random.default_rng(seed)
    n_px = points_per_cycle

    e_g = _ou(n_cycles, n_px, g0, tau_cycles, rng)
    e_ind = _ou(n_cycles, n_px, g0, tau_cycles, rng)
    rho = float(np.clip(shared_fraction, 0.0, 1.0))
    e_r = rho * e_g + np.sqrt(max(1.0 - rho ** 2, 0.0)) * e_ind

    ramp = np.linspace(1.0, 1.0 - bleach_fraction, n_cycles)[:, None]
    lam_g = np.clip(mean_counts * (1.0 + e_g) * ramp, 0.05, None)
    lam_r = np.clip(mean_counts * red_ratio * (1.0 + e_r) * ramp, 0.05, None)

    def encode(line: np.ndarray) -> np.ndarray:
        """把一条线（ppc 个像素的期望光子数）编成 正扫 + 回扫 两段。"""
        fwd = line
        # 解码器会做：反向 → 平移 shift → 乘 gain，因此这里先把这些逆操作做掉
        bwd_true = np.roll(line, -backward_shift) / backward_gain
        bwd = bwd_true[::-1]
        return np.concatenate([rng.poisson(fwd), rng.poisson(bwd)])

    stream_g = np.concatenate([encode(lam_g[i]) for i in range(n_cycles)])
    stream_r = np.concatenate([encode(lam_r[i]) for i in range(n_cycles)])

    truth = {
        "n_cycles": n_cycles,
        "points_per_cycle": points_per_cycle,
        "mean_counts_green": mean_counts,
        "mean_counts_red": mean_counts * red_ratio,
        "g0": g0,
        "tau_cycles": tau_cycles,
        "tau_s": tau_cycles * cycle_period,
        "bleach_fraction": bleach_fraction,
        "backward_gain": backward_gain,
        "backward_shift": backward_shift,
        "shared_fraction_ccf": rho,
        "cycle_period_s": cycle_period,
        "dwell_s": cycle_period / (2 * points_per_cycle),
    }
    return stream_g, stream_r, truth


def write_dataset(out_dir: str, seed: int = 0, **kw) -> dict:
    """写出 ScanCountData1/2.txt + truth.json（真数据 + 阴性对照）。"""
    os.makedirs(out_dir, exist_ok=True)
    truth_all = {}

    g, r, truth = simulate(seed=seed, **kw)
    np.savetxt(os.path.join(out_dir, "ScanCountData1.txt"), g, fmt="%d")
    np.savetxt(os.path.join(out_dir, "ScanCountData2.txt"), r, fmt="%d")
    truth_all["sample"] = truth

    g0_neg, r0_neg, truth_neg = simulate(seed=seed + 100, g0=0.0, **kw)
    np.savetxt(os.path.join(out_dir, "ScanCountData1_negative.txt"), g0_neg, fmt="%d")
    np.savetxt(os.path.join(out_dir, "ScanCountData2_negative.txt"), r0_neg, fmt="%d")
    truth_all["negative"] = truth_neg

    with open(os.path.join(out_dir, "truth.json"), "w", encoding="utf-8") as fh:
        json.dump(truth_all, fh, indent=2, ensure_ascii=False)
    return truth_all


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    t = write_dataset(os.path.join(here, "data"))
    print(json.dumps(t["sample"], indent=2, ensure_ascii=False))
