"""批量处理：把一个目录的数据跑成一张表。

这张表就是"评测表"的雏形：每一行是一份数据，列是判据与拟合结果，
按列排序就能回答"哪几份能用、为什么其余的不能用"。
"""

from __future__ import annotations

import os
from typing import Iterable

import numpy as np
import pandas as pd

from .bleach import correct_stack
from .correlate import log_bin, stack_acf
from .deinterleave import deinterleave
from .fit import compare_models
from .io import read_counts
from .qc import assess_stack


def analyse_one(
    path: str,
    points_per_cycle: int = 10,
    cycle_period: float = 1e-3,
    shift: int = 1,
    bleach_method: str = "rolling",
    bleach_window: int = 2000,
    skip_cycles: int = 200,
    max_lag_cycles: int = 200,
    models: tuple[str, ...] = ("exp", "g2d"),
) -> dict:
    """单文件端到端：读 → 解交织 → 去漂白 → QC → 跨圈 ACF → 拟合。"""
    counts = read_counts(path)
    dec = deinterleave(counts, points_per_cycle=points_per_cycle, shift=shift)
    stack = dec.stack[skip_cycles:]
    stack = correct_stack(stack, method=bleach_method, window=bleach_window)

    qc = assess_stack(stack, cycle_period=cycle_period / 2)
    q_med = float(np.nanmedian([r["q"] for r in qc]))
    mean_c = float(np.nanmedian([r["mean"] for r in qc]))

    g = stack_acf(stack, max_lag=max_lag_cycles)
    lags = np.arange(g.size) * (cycle_period / 2.0)
    tau_b, g_b = log_bin(lags, g, nbins=25)
    cmp = compare_models(tau_b, g_b, candidates=models)
    best = cmp["best"]

    row = {
        "file": os.path.basename(path),
        "q_median": q_med,
        "mean_counts": mean_c,
        "gain_backward": dec.gain,
        "verdict": qc[0]["verdict"] if qc else "n/a",
        "model": best["model"] if best else "none",
        "r2": best["r2"] if best else float("nan"),
        "bic": best["bic"] if best else float("nan"),
    }
    if best:
        for k, v in best["params"].items():
            row[k] = v
    return row


def analyse_dir(paths: Iterable[str], **kw) -> pd.DataFrame:
    rows = []
    for p in paths:
        try:
            rows.append(analyse_one(p, **kw))
        except Exception as exc:  # noqa: BLE001
            rows.append({"file": os.path.basename(p), "error": repr(exc)})
    df = pd.DataFrame(rows)
    if "q_median" in df.columns:
        df = df.sort_values("q_median", ascending=False)
    return df
