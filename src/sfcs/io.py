"""读入原始计数流。

仪器（NI 计数卡 + 振镜）把每个采样点的光子数按行写成文本，一行一个整数；
不同厂商软件也会写成单列无表头，或带若干行说明。这里只做一件事：
把文件读成一维 float 数组，坏行不静默吞掉。
"""

from __future__ import annotations

import os
import numpy as np


def read_counts(path: str, column: int = 0) -> np.ndarray:
    """读一维计数流。

    Parameters
    ----------
    path : str
        文本文件路径。每行一个或若干以空白/逗号分隔的数值。
    column : int
        多列文件取第几列（0 起）。

    Returns
    -------
    np.ndarray
        shape (n,)，float64，单位是 counts per sampling point。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    values: list[float] = []
    bad_lines = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            s = line.strip().replace(",", " ").replace("\t", " ")
            if not s:
                continue
            parts = s.split()
            try:
                values.append(float(parts[column]))
            except (IndexError, ValueError):
                bad_lines += 1
    if not values:
        raise ValueError(f"no numeric column found in {path}")
    if bad_lines:
        # 不静默：文件头有说明行是常态，但如果坏行占比很高，说明口径不对。
        frac = bad_lines / (bad_lines + len(values))
        if frac > 0.05:
            raise ValueError(
                f"{path}: {bad_lines}/{bad_lines + len(values)} lines unparsable "
                f"— check the column index / delimiter"
            )
    return np.asarray(values, dtype=np.float64)


def read_stack(path: str, points_per_cycle: int, bidirectional: bool = True) -> np.ndarray:
    """读成 (圈, 像素) 矩阵，不做事先解交织。

    仅当数据已经是单向、每圈固定点数时使用；双边扫描请先走 deinterleave()。
    """
    counts = read_counts(path)
    step = points_per_cycle * (2 if bidirectional else 1)
    n = counts.size // step
    if n == 0:
        raise ValueError(f"{path}: fewer than one cycle ({step} samples)")
    trimmed = counts[: n * step]
    return trimmed.reshape(n, step)
