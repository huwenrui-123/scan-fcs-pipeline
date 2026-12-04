"""sfcs — scanning FCS / FCCS analysis toolkit.

一套面向"线扫描 / 像素驻留"型荧光相关光谱数据的分析与质检工具：
读入原始计数流 → 双边扫描解交织 → 漂白校正 → 自/互相关 → 模型拟合 → 质量判定 → 出图。

设计原则：先判断数据是否具备定量条件，再谈拟合出来的数值。
"""

from .io import read_counts, read_stack
from .deinterleave import deinterleave
from .bleach import correct_bleach
from .correlate import acf_fft, ccf_fft, stack_acf, stack_ccf, pixel_acf, log_bin
from .qc import assess, fano_factor, q_factor, shot_floor
from .fit import fit, compare_models
from . import models

__version__ = "0.1.0"

__all__ = [
    "read_counts", "read_stack", "deinterleave", "correct_bleach",
    "acf_fft", "ccf_fft", "stack_acf", "stack_ccf", "pixel_acf", "log_bin",
    "assess", "fano_factor", "q_factor", "shot_floor",
    "fit", "compare_models", "models",
]
