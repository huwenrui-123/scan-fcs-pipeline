"""端到端示例：合成数据 → 质量判定 → ACF/CCF → 模型选择 → 出图。

运行：
    python examples/run_demo.py

输出写到 examples/demo_output/：
    acf_ccf_sample.png     双栏相关曲线（真样本）
    acf_ccf_negative.png   双栏相关曲线（阴性对照）
    summary.csv            判据 + 拟合参数一张表
    report.txt             与 ground truth 的对照

示例要同时成立三件事：
1. 有真值的数据，τ 能被回收（真样本）；
2. 没有分子的数据，判定为散粒噪声主导、拟合结果不采纳（负对照）；
3. 双边增益能被估回来（真值 1.15）。
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from sfcs import bleach, correlate, models, plot, qc  # noqa: E402
from sfcs.deinterleave import deinterleave  # noqa: E402
from sfcs.fit import compare_models  # noqa: E402
from sfcs.io import read_counts  # noqa: E402
from make_synthetic import write_dataset  # noqa: E402

DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "demo_output")
PPC = 10
CYCLE_PERIOD = 2e-3          # 一往一返 2 ms（100 us 驻留 × 20 采样）
SKIP_CYCLES = 200            # 丢掉启动段
MAX_LAG_CYCLES = 200
CANDIDATES = ("exp", "g2d")


def _plot_fit(res):
    if not res:
        return None
    return {
        "func": models.MODELS[res["model"]]["func"],
        "params": res["params"],
        "pnames": models.MODELS[res["model"]]["pnames"],
        "r2": res["r2"],
    }


def run_channel(path_g: str, path_r: str, label: str) -> dict:
    raw_g = read_counts(path_g)
    raw_r = read_counts(path_r)

    dec_g = deinterleave(raw_g, points_per_cycle=PPC, shift=1)
    dec_r = deinterleave(raw_r, points_per_cycle=PPC, shift=1)

    stack_g = bleach.correct_stack(dec_g.stack[SKIP_CYCLES:], n_blocks=50)
    stack_r = bleach.correct_stack(dec_r.stack[SKIP_CYCLES:], n_blocks=50)

    qc_rows = qc.assess_stack(stack_g, cycle_period=CYCLE_PERIOD / 2)
    q_med = float(np.nanmedian([r["q"] for r in qc_rows]))
    v = qc.verdict(q_med)

    g_acf = correlate.stack_acf(stack_g, max_lag=MAX_LAG_CYCLES)
    g_ccf = correlate.stack_ccf(stack_g, stack_r, max_lag=MAX_LAG_CYCLES)
    lags = np.arange(g_acf.size) * (CYCLE_PERIOD / 2)

    tau_a, acf_b = correlate.log_bin(lags, g_acf, nbins=32)
    tau_c, ccf_b = correlate.log_bin(lags, g_ccf, nbins=32)

    cmp_acf = compare_models(tau_a, acf_b, candidates=CANDIDATES, criterion="bic")
    cmp_ccf = compare_models(tau_c, ccf_b, candidates=CANDIDATES, criterion="bic")
    best_a, best_c = cmp_acf["best"], cmp_ccf["best"]

    img = plot.plot_acf_ccf(
        tau_a, acf_b, tau_c, ccf_b,
        fit_acf=_plot_fit(best_a), fit_ccf=_plot_fit(best_c),
        title=f"scan FCCS | {label}",
        out_path=os.path.join(OUT, f"acf_ccf_{label}.png"),
    )

    def tau_ms(res):
        if not res:
            return np.nan
        p = res["params"]
        return 1e3 * p.get("tau", p.get("td", np.nan))

    return {
        "dataset": label,
        "n_samples": int(raw_g.size),
        "mean_counts_per_px": float(np.nanmedian([r["mean"] for r in qc_rows])),
        "q_median": q_med,
        "verdict": v,
        "accepted": v == "usable",
        "gain_backward_est": dec_g.gain,
        "acf_model": best_a["model"] if best_a else "none",
        "acf_r2": best_a["r2"] if best_a else np.nan,
        "acf_g0": best_a["params"].get("g0", np.nan) if best_a else np.nan,
        "acf_tau_ms": tau_ms(best_a),
        "ccf_model": best_c["model"] if best_c else "none",
        "ccf_g0": best_c["params"].get("g0", np.nan) if best_c else np.nan,
        "ccf_r2": best_c["r2"] if best_c else np.nan,
        "figure": os.path.basename(img),
        "model_table": "; ".join(
            f"{r['model']}: R2={r['r2']:.3f}, BIC={r['bic']:.1f}"
            for r in cmp_acf["all"] if r.get("ok")
        ),
    }


def build_report(rows, truth):
    L = ["=== 回收结果 vs ground truth ==="]
    head = ("数据集", "q", "判定", "模型", "tau_rec(ms)", "tau_true(ms)", "R2", "采纳")
    L.append("{:<10}{:>7}{:>22}{:>7}{:>12}{:>13}{:>8}{:>6}".format(*head))
    for r in rows:
        L.append("{:<10}{:>7.2f}{:>22}{:>7}{:>12.2f}{:>13.2f}{:>8.3f}{:>6}".format(
            r["dataset"], r["q_median"], r["verdict"], r["acf_model"],
            r["acf_tau_ms"], truth["tau_s"] * 1e3, r["acf_r2"],
            "是" if r["accepted"] else "否",
        ))
    L.append("")
    s = rows[0]
    L.append("双边增益估计 {:.3f}（真值 {:.2f}）".format(s["gain_backward_est"], truth["backward_gain"]))
    dev = abs(s["acf_tau_ms"] - truth["tau_s"] * 1e3) / (truth["tau_s"] * 1e3) * 100
    L.append("ACF G0 {:.4f}（真值 {:.3f}）；tau 偏差 {:.1f}%".format(s["acf_g0"], truth["g0"], dev))
    ratio = s["ccf_g0"] / s["acf_g0"] if s["acf_g0"] else float("nan")
    L.append("CCF/ACF 幅度比 {:.2f}（合成设定的共享比例 {:.2f}）".format(
        ratio, truth["shared_fraction_ccf"]))
    L.append("")
    neg = rows[1]
    L.append("阴性对照：q = {:.3f}，判定「{}」。".format(neg["q_median"], neg["verdict"]))
    L.append("拟合器依然会输出一条曲线，但 R2 为负。这不是模型选错，")
    L.append("而是数据里没有可供拟合的分子涨落；按判据一律不采纳。")
    return "\n".join(L)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(os.path.join(DATA, "ScanCountData1.txt")):
        write_dataset(DATA)

    rows = [
        run_channel(os.path.join(DATA, "ScanCountData1.txt"),
                    os.path.join(DATA, "ScanCountData2.txt"), "sample"),
        run_channel(os.path.join(DATA, "ScanCountData1_negative.txt"),
                    os.path.join(DATA, "ScanCountData2_negative.txt"), "negative"),
    ]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(DATA, "truth.json"), "r", encoding="utf-8") as fh:
        truth = json.load(fh)["sample"]

    text = build_report(rows, truth)
    with open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print("\n产物目录:", OUT)


if __name__ == "__main__":
    main()
